"""Run the two MLP filters and Tree-Bloom on the shared workload."""

import argparse
from hashlib import sha256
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
from learned_bloom_fit import choose_layout, training_candidates
from node_bloom_search import NodeBloomSearch
from query_timing import compare_query_time, timing_queries
from workload_metadata import workload_metadata


SEED = 9419
BITS_PER_KEY = 10
SPLIT = "80-20"
QUERY_REPEATS = 9
LEARNED_HIDDEN_UNITS = 16
NAMES = ("ada-bf", "fast-plbf", "ember2017", "random-uint64")
LEARNED_METHODS = ("Learned", "Sandwich")
METHODS = (*LEARNED_METHODS, "Tree-Bloom")


def measured_filter(model, threshold, backup, front):
    def contains(key, features):
        if front is not None and not front.fast_contains(key):
            return False
        score = model.score_features(np.asarray(features, dtype=float)[None, :])[0]
        return score >= threshold or backup.fast_contains(key)

    def accepts(key, score):
        return (front is None or front.fast_contains(key)) and (score >= threshold or backup.fast_contains(key))

    return SimpleNamespace(contains=contains, accepts=accepts)


def run_learned(name, dataset, groups, sample, budget, methods):
    """Fit one MLP, then compare the two structures at the same total budget."""
    members, training, _, _, test = groups
    start = perf_counter()
    labels = np.repeat([1, 0], (len(members), len(training)))
    model = MLPScorer(dataset.features, members + training, labels, SEED,
                      hidden_units=LEARNED_HIDDEN_UNITS, early_stopping=False)
    member_scores = model(members)
    candidates = training_candidates(member_scores, model(training))
    shared_prep = perf_counter() - start
    metadata_bytes = BloomFilter.HASH_COUNT_BYTES + LearnedBloomFilter.THRESHOLD_BYTES
    weights = (model.input_weights, model.hidden_bias, model.output_weights, model.output_bias)
    model_hash = sha256(b"".join(weight.tobytes() for weight in weights)).hexdigest()
    bitmap_bytes = budget - model.size_bytes - metadata_bytes

    filters = {}
    rows = {}
    for method in methods:
        start = perf_counter()
        layout = choose_layout(candidates, bitmap_bytes, with_front=method == "Sandwich")
        learned = LearnedBloomFilter.build(members, model, layout.threshold, layout.backup_bytes,
                                           member_scores=member_scores)
        front = None
        overhead = metadata_bytes
        if layout.front_bytes:
            front = BloomFilter(layout.front_bytes, len(members), hash_person=b"sandwich-front")
            for key in members:
                front.add(key)
            overhead += BloomFilter.HASH_COUNT_BYTES
        filters[method] = measured_filter(model, layout.threshold, learned.backup, front)
        used = model.size_bytes + overhead + layout.front_bytes + layout.backup_bytes
        rows[method] = dict(dataset=name, method=method, seed=SEED, split=SPLIT, bits_per_key=BITS_PER_KEY,
                            budget_bytes=budget, used_bytes=used, prep_seconds=shared_prep + perf_counter() - start,
                            query_mode="scalar", train_nonmembers=len(training), hidden_units=LEARNED_HIDDEN_UNITS,
                            score_model_sha256=model_hash, scorer_bytes=model.size_bytes, metadata_bytes=overhead,
                            threshold=layout.threshold, estimated_training_fpr=layout.estimated_fpr,
                            front_bytes=layout.front_bytes, backup_bytes=layout.backup_bytes,
                            backup_keys=learned.backup.key_count, early_stopping=False)

    sample_scores = model.score_features(np.asarray([features for _, features in sample], dtype=float))
    for fitted in filters.values():
        if any(fitted.contains(key, features) != fitted.accepts(key, score)
               for (key, features), score in zip(sample, sample_scores, strict=True)):
            raise RuntimeError("Learned Bloom scalar and batch results differ")
    first, last = filters[next(iter(filters))], filters[next(reversed(filters))]
    latencies = compare_query_time(first, last, sample, repeats=QUERY_REPEATS)
    test_scores = model(test)
    for method, query_ns in zip(methods, latencies):
        start = perf_counter()
        fitted = filters[method]
        fp = int(sum(fitted.accepts(key, score) for key, score in zip(test, test_scores, strict=True)))
        fn = int(len(members) - sum(fitted.accepts(key, score) for key, score in zip(members, member_scores, strict=True)))
        if fn or rows[method]["used_bytes"] != budget:
            raise RuntimeError(f"{method} returned {fn} false negatives or failed to match the budget")
        yield dict(rows[method], fp=fp, fn=fn, fpr=fp / len(test), single_query_ns=query_ns,
                   test_seconds=perf_counter() - start)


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
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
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
            remaining = [method for method in dict.fromkeys(args.methods) if (name, method) not in finished]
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

            learned = [method for method in remaining if method in LEARNED_METHODS]
            rows = []
            if learned:
                print(f"{name}: fitting the shared MLP for {', '.join(learned)}", flush=True)
                rows.extend(run_learned(name, dataset, groups, sample, budget, learned))
            if "Tree-Bloom" in remaining:
                print(f"{name}: fitting Tree-Bloom at {budget:,} bytes", flush=True)
                rows.append(run_tree(name, dataset, groups, sample, budget))
            for row in rows:
                row.update(metadata, query_repeats=QUERY_REPEATS, load_seconds=load_seconds,
                           timing_threads=1, timing_batch="python-bloom")
                verify(row)
                encoded = json.dumps(row)
                output.write(encoded + "\n")
                output.flush()
                print(encoded, flush=True)
            del groups, sample


if __name__ == "__main__":
    main()
