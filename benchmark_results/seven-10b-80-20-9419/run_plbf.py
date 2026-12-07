"""Measure the author's two fixed-space partitioned learned Bloom filters."""

import argparse
import base64
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark_datasets import DATASETS
from benchmark_plbf import REGION_BYTES, THRESHOLD_BYTES
from benchmark_protocol import workload
from compact_scores import PackedForest, load_compact_model
from query_timing import compare_query_time, timing_queries
from workload_metadata import workload_metadata


SEED = 9419
SPLIT = "80-20"
BITS = 10
SEGMENTS = 50
REGIONS = 5
QUERY_REPEATS = 9
ROUNDS = 10
DATASET_NAMES = ("fast-plbf", "ada-bf", "ember2017", "random-uint64")
SCORER_PARAMS = {
    "objective": "binary", "num_leaves": 15, "max_depth": 4, "learning_rate": .12,
    "min_data_in_leaf": 20, "num_threads": 1, "verbosity": -1, "seed": SEED,
    "deterministic": True, "force_col_wise": True,
}


def upstream_classes():
    if find_spec("bloom_filter") is None:
        sys.path.append(str(ROOT / ".local-author-dependencies"))
    if version("bloom-filter") != "1.3.3":
        raise RuntimeError("The upstream requirements specify bloom-filter==1.3.3")
    from PLBFs.FastPLBF_M import FastPLBF_M
    from PLBFs.PLBF_M import PLBF_M

    return PLBF_M, FastPLBF_M


def feature_matrix(dataset, keys):
    return np.asarray([dataset.features(key) for key in keys], dtype=np.float32)


def train_scorer(dataset, members, training):
    rows = feature_matrix(dataset, members + training)
    labels = np.arange(len(rows)) < len(members)
    booster = lgb.train(SCORER_PARAMS, lgb.Dataset(rows, label=labels), num_boost_round=ROUNDS)
    forest = PackedForest.from_booster(booster)
    rounds = len(forest.roots)
    packed = forest.pack(rounds)
    scores = forest.predict_prefixes(rows, (rounds,))[0]
    return forest, packed, scores[:len(members)].tolist(), scores[len(members):].tolist()


def gate_signature(fitted):
    """Capture exactly the state a compact query representation must read."""
    return tuple(None if gate is None else (gate.num_bits_m, gate.num_probes_k, gate.backend.array_)
                 for gate in fitted.backup_bloom_filters[1:])


def bitmap_bytes(fitted):
    gates = (gate for gate in gate_signature(fitted) if gate is not None)
    return sum(len(bitmap) * bitmap.itemsize for _, _, bitmap in gates)


def construct(method, inputs, bits):
    start = perf_counter()
    fitted = method(*inputs, float(bits), SEGMENTS, REGIONS)
    return fitted, perf_counter() - start


def fit_bitmap_budget(method, inputs, available):
    """Check real native allocations and count unsuccessful sizing work for both methods."""
    bits = 8 * available
    sizing_seconds = 0.0
    for attempt in range(1, 9):
        fitted, elapsed = construct(method, inputs, bits)
        actual = bitmap_bytes(fitted)
        if actual <= available:
            return fitted, elapsed, sizing_seconds, bits, attempt
        sizing_seconds += elapsed
        bits = min(bits - 32, bits * available // actual - 32)
        if bits <= 0:
            break
    raise RuntimeError("The native Bloom bitmaps did not fit the byte limit")


def match_all(fitted, keys, scores):
    return np.fromiter((fitted.contains(key, score) for key, score in zip(keys, scores, strict=True)),
                       dtype=bool, count=len(keys))


def online_query(fitted, predict):
    def contains(key, features):
        return fitted.contains(key, predict(features))

    return SimpleNamespace(contains=contains)


def benchmark(name, plbf, fastplbf):
    dataset = DATASETS[name]
    groups = workload(dataset, SEED, split=SPLIT)
    members, training, _, _, test = groups
    sample = timing_queries(dataset, members, test)
    metadata = workload_metadata(groups, sample)
    if metadata["sample_size"] != 960:
        raise RuntimeError("Expected 960 pre-extracted queries in the shared timing sample")
    budget = BITS * metadata["members"] // 8
    print(f"{name}: fitting one fixed scorer to {len(members):,} member observations and "
          f"{len(training):,} development nonmembers", flush=True)

    start = perf_counter()
    forest, packed, positive, negative = train_scorer(dataset, members, training)
    fit_score_seconds = perf_counter() - start
    threshold_bytes = (REGIONS - 1) * THRESHOLD_BYTES
    metadata_bytes = threshold_bytes + REGIONS * REGION_BYTES
    available = budget - len(packed) - metadata_bytes
    if available < REGIONS:
        raise RuntimeError("The packed scorer and partition metadata exhaust the byte limit")
    print(f"{name}: constructing both upstream filters, {available:,} bytes available for Bloom bitmaps",
          flush=True)
    inputs = (members, positive, negative)
    fast, fast_seconds, sizing_seconds, bits, attempts = fit_bitmap_budget(fastplbf, inputs, available)
    slow, slow_seconds = construct(plbf, inputs, bits)
    if fast.t != slow.t or fast.f != slow.f or gate_signature(fast) != gate_signature(slow):
        raise RuntimeError("The upstream methods did not produce identical partitions and bitmaps")

    test_scores = forest.predict_prefixes(feature_matrix(dataset, test), (len(forest.roots),))[0]
    test_matches = match_all(fast, test, test_scores)
    if not np.array_equal(test_matches, match_all(slow, test, test_scores)):
        raise RuntimeError("The two upstream methods disagree on held-out decisions")
    fn = len(members) - int(match_all(fast, members, positive).sum())
    if fn or not np.all(match_all(slow, members, positive)):
        raise RuntimeError("An upstream filter rejected a member observation")

    model = {"kind": "compact-lightgbm", "payload": base64.b64encode(packed).decode("ascii")}
    scalar_predict = load_compact_model(model).fast_predict
    batch_sample = forest.predict_prefixes(np.asarray([features for _, features in sample], dtype=np.float32),
                                           (len(forest.roots),))[0]
    scalar_sample = np.fromiter((scalar_predict(features) for _, features in sample), dtype=np.float64, count=len(sample))
    if not np.array_equal(batch_sample, scalar_sample):
        raise RuntimeError("Online and batch scoring differ on the shared query sample")
    slow_query, fast_query = (online_query(fitted, scalar_predict) for fitted in (slow, fast))
    latencies = compare_query_time(slow_query, fast_query, sample, repeats=QUERY_REPEATS)
    common = dict(dataset=name, seed=SEED, split=SPLIT, bits_per_key=BITS, **metadata,
                  fp=int(test_matches.sum()), fn=0, fpr=float(test_matches.mean()), budget_bytes=budget,
                  scoring="compact-lightgbm", scoring_params=SCORER_PARAMS, scoring_rounds=ROUNDS,
                  scoring_trees=len(forest.roots), score_model_bytes=len(packed),
                  score_model_sha256=hashlib.sha256(packed).hexdigest(), partition_metadata_bytes=metadata_bytes,
                  bloom_filter_version=version("bloom-filter"), lightgbm_version=lgb.__version__,
                  segments=SEGMENTS, regions=REGIONS, thresholds=fast.t, region_error_rates=fast.f,
                  bitmap_budget_input_bits=bits, bitmap_budget_attempts=attempts, query_mode="single-mixed",
                  query_repeats=QUERY_REPEATS, fit_and_score_seconds=fit_score_seconds,
                  budget_selection_seconds=sizing_seconds)
    for label, fitted, elapsed, latency in zip(("PLBF", "FastPLBF"), (slow, fast), (slow_seconds, fast_seconds),
                                               latencies, strict=True):
        bitmap = bitmap_bytes(fitted)
        used = len(packed) + metadata_bytes + bitmap
        if used > budget:
            raise RuntimeError(f"{label} exceeds the enforced capacity")
        yield dict(method=label, implementation=type(fitted).__module__, **common, bitmap_bytes=bitmap,
                   used_bytes=used, construct_seconds=elapsed, prep_seconds=fit_score_seconds + sizing_seconds + elapsed,
                   query_ns=latency)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=DATASET_NAMES, default=DATASET_NAMES)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("plbf-results.jsonl"))
    args = parser.parse_args()
    if len(args.dataset) != len(set(args.dataset)):
        parser.error("Each dataset may be specified once")
    plbf, fastplbf = upstream_classes()
    with args.output.open("x", encoding="utf-8") as stream, threadpool_limits(limits=1):
        for name in args.dataset:
            for record in benchmark(name, plbf, fastplbf):
                encoded = json.dumps(record, allow_nan=False)
                print(encoded, file=stream, flush=True)
                print(encoded, flush=True)


if __name__ == "__main__":
    main()
