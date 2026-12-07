"""Run Learned Bloom and Tree-Bloom on the shared seven-method workload."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark_bloom import MLPScorer
from benchmark_datasets import DATASETS
from benchmark_node_bloom import _measure
from benchmark_protocol import workload
from bloom_filters import BloomFilter, LearnedBloomFilter
from node_bloom_search import NodeBloomSearch
from query_timing import compare_query_time, timing_queries
from workload_metadata import workload_metadata


SEED = 9419
BITS_PER_KEY = 10
SPLIT = "80-20"
QUERY_REPEATS = 9
LEARNED_THRESHOLD = 0.5
LEARNED_HIDDEN_UNITS = 16
NAMES = ("ada-bf", "fast-plbf", "ember2017", "random-uint64")
METHODS = ("Learned", "Tree-Bloom")


def run_learned(name, dataset, groups, sample, budget):
    """Evaluate the fixed 0.5 threshold after fitting the 16-unit MLP."""
    members, training, _, _, test = groups
    start = perf_counter()
    labels = np.repeat([1, 0], (len(members), len(training)))
    model = MLPScorer(dataset.features, members + training, labels, SEED,
                      hidden_units=LEARNED_HIDDEN_UNITS, early_stopping=False)
    header_bytes = BloomFilter.HASH_COUNT_BYTES + LearnedBloomFilter.THRESHOLD_BYTES
    backup_bytes = budget - model.size_bytes - header_bytes
    learned = LearnedBloomFilter.build(members, model, LEARNED_THRESHOLD, backup_bytes)
    prep_seconds = perf_counter() - start

    start = perf_counter()

    def contains(key, features):
        score = model.score_features(np.asarray(features, dtype=float)[None, :])[0]
        return score >= LEARNED_THRESHOLD or learned.backup.fast_contains(key)

    sample_keys = [key for key, _ in sample]
    if any(contains(key, features) != expected
           for (key, features), expected in zip(sample, learned.contains_many(sample_keys), strict=True)):
        raise RuntimeError("Learned Bloom scalar and batch results differ")
    query = SimpleNamespace(contains=contains)
    query_ns, _ = compare_query_time(query, query, sample, repeats=QUERY_REPEATS)
    fp = int(sum(learned.contains_many(test)))
    fn = int(len(members) - sum(learned.contains_many(members)))
    used = model.size_bytes + len(learned.backup.bits) + header_bytes
    if fn or used > budget:
        raise RuntimeError(f"Learned Bloom returned {fn} false negatives or exceeded {budget} bytes")
    return dict(dataset=name, method="Learned", seed=SEED, split=SPLIT, bits_per_key=BITS_PER_KEY,
                budget_bytes=budget, used_bytes=used, fp=fp, fn=fn, fpr=fp / len(test),
                prep_seconds=prep_seconds, test_seconds=perf_counter() - start,
                single_query_ns=query_ns, query_mode="scalar", train_nonmembers=len(training),
                hidden_units=LEARNED_HIDDEN_UNITS, threshold=LEARNED_THRESHOLD,
                backup_keys=learned.backup.key_count, early_stopping=False)


def run_tree(name, dataset, groups, sample, budget):
    members, _, _, _, test = groups
    start = perf_counter()
    search = NodeBloomSearch(dataset, groups, (BITS_PER_KEY,), SEED, max_leaves=256)
    # The standard cold-start path selects accuracy without a fitted FastPLBF latency gate.
    selected, eligible = search.choose(budget, lambda lookup: True)
    prep_seconds = perf_counter() - start
    if not eligible:
        raise RuntimeError("Tree-Bloom did not choose a candidate")

    start = perf_counter()
    state, online, fp, fn = _measure(selected, dataset, members, test, budget)
    query = SimpleNamespace(contains=online)
    query_ns, _ = compare_query_time(query, query, sample, repeats=QUERY_REPEATS)
    return dict(dataset=name, method="Tree-Bloom", seed=SEED, split=SPLIT, bits_per_key=BITS_PER_KEY,
                budget_bytes=budget, used_bytes=state["packed_bytes"], fp=fp, fn=fn, fpr=fp / len(test),
                prep_seconds=prep_seconds, test_seconds=perf_counter() - start,
                single_query_ns=query_ns, query_mode="scalar", selection_mode="cold-start-no-fastplbf-latency-gate",
                tree_model=selected.model, tree_gate_count=selected.gate_count)


def verify(record):
    fp, fn = record["fp"], record["fn"]
    assert record["seed"] == SEED and record["split"] == SPLIT and record["bits_per_key"] == BITS_PER_KEY
    assert record["dataset"] in NAMES and record["method"] in METHODS
    assert record["query_mode"] == "scalar" and record["query_repeats"] == QUERY_REPEATS
    assert record["sample_size"] == 960 and len(record["test_sha256"]) == len(record["sample_sha256"]) == 64
    assert 0 <= fp <= record["test"] and fn == 0 and record["fpr"] == fp / record["test"]
    assert 0 < record["used_bytes"] <= record["budget_bytes"] == record["members"] * BITS_PER_KEY // 8
    assert record["single_query_ns"] > 0 and isfinite(record["single_query_ns"])
    assert record["prep_seconds"] >= 0 and record["test_seconds"] >= 0 and record["load_seconds"] >= 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("tree-learned-results.jsonl"))
    args = parser.parse_args()
    finished = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            verify(record)
            pair = (record["dataset"], record["method"])
            if pair in finished:
                raise ValueError(f"Duplicate result for {pair}")
            finished[pair] = record

    with args.output.open("a", encoding="utf-8") as output, threadpool_limits(limits=1):
        for name in dict.fromkeys(args.dataset):
            remaining = [method for method in METHODS if (name, method) not in finished]
            if not remaining:
                continue
            dataset = DATASETS[name]
            print(f"{name}: loading common {SPLIT} workload", flush=True)
            start = perf_counter()
            groups = workload(dataset, SEED, split=SPLIT)
            load_seconds = perf_counter() - start
            sample = timing_queries(dataset, groups[0], groups[-1])
            metadata = workload_metadata(groups, sample)
            for method in METHODS:
                past = finished.get((name, method))
                if past and any(past[field] != value for field, value in metadata.items()):
                    raise ValueError(f"Workload changed since the existing {name} {method} result")
            budget = metadata["members"] * BITS_PER_KEY // 8

            for method in remaining:
                if method == "Learned":
                    print(f"{name}: fitting fixed-threshold Learned Bloom", flush=True)
                    row = run_learned(name, dataset, groups, sample, budget)
                else:
                    print(f"{name}: fitting Tree-Bloom at {budget:,} bytes", flush=True)
                    row = run_tree(name, dataset, groups, sample, budget)
                row.update(metadata, query_repeats=QUERY_REPEATS, load_seconds=load_seconds,
                           timing_threads=1, timing_batch="tree-and-learned")
                verify(row)
                encoded = json.dumps(row)
                output.write(encoded + "\n")
                output.flush()
                print(encoded, flush=True)
            del groups, sample


if __name__ == "__main__":
    main()
