"""Measure native Bloom, Sandwich, and CLBF at 10 bits per key."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from threadpoolctl import threadpool_limits

from benchmark_clbf import NativeCLBF, write_split
from benchmark_datasets import DATASETS as BUILTIN_DATASETS
from benchmark_protocol import workload
from query_timing import timing_queries
from workload_metadata import workload_metadata


DATASETS = ("fast-plbf", "ada-bf", "random-uint64", "ember2017")
VARIANTS = {"Bloom": "bloom", "Sandwich": "sandwichedlbf", "CLBF": "clbf"}
SEED = 9419
BITS = 10
BOOSTING_ROUNDS = (100, 50, 25)
SANDWICH_ROUNDS = {"ada-bf": 50}
LAYOUT_RULE = "closest feasible native serialization from an FPR bracket and geometric bisection"
DIRECT_RULE = "allocate native Bloom words from the fixed total budget"
TIMING = "single-mixed"


def emit(**row):
    print(json.dumps(row, ensure_ascii=False), flush=True)


@dataclass(frozen=True)
class Candidate:
    target: float | None
    directory: Path
    used: int
    seconds: float


def read_native_result(native, work, variant, model, split, size, member):
    directory = work / f"{variant}-{'members' if member else 'test'}"
    features = () if variant == "bloom" else ("-x", split.features)
    output = native.invoke(f"test_{variant}", work, "-k", split.key, *features, "-y", split.labels,
                           "-m", model, "-o", directory, "-p", int(member), "-q", size,
                           lock=variant != "bloom")
    path = directory / "result.json"
    if not path.is_file():
        raise RuntimeError(f"Original test did not produce a result: {output[-1000:]}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["query_pos_num" if member else "query_neg_num"] != size:
        raise RuntimeError("Original test did not evaluate the entire requested split")
    return result


def fit_budget(native, work, variant, inputs, cap, name, *, rounds=None):
    attempts = []
    candidates = []

    def build(target):
        model = work / f"{variant}-{rounds or 0}-{len(attempts)}"
        began = perf_counter()
        try:
            native.invoke(f"construct_{variant}", work, *inputs, "-o", model, "-f", target,
                          lock=variant != "bloom")
            used = (model / f"{variant}_model.bin").stat().st_size
        except (OSError, RuntimeError, ValueError) as error:
            attempt = dict(target_fpr=target, seconds=perf_counter() - began, error=str(error)[-1000:])
            attempts.append(attempt)
            emit(event="capacity-attempt", dataset=name, variant=variant, xgboost_rounds=rounds, **attempt)
            return None
        candidate = Candidate(target, model, used, perf_counter() - began)
        candidates.append(candidate)
        attempt = dict(target_fpr=target, used_bytes=used, seconds=candidate.seconds)
        attempts.append(attempt)
        emit(event="capacity-attempt", dataset=name, variant=variant, xgboost_rounds=rounds, **attempt)
        return candidate

    # First bracket a feasible FPR; candidate decisions depend only on serialized size.
    start = 0.01
    first = build(start)
    low = high = None
    if first is not None and first.used <= cap:
        high = first.target
        for exponent in range(1, 15):
            target = start / 2**exponent
            candidate = build(target)
            if candidate is None or candidate.used > cap:
                low = target
                break
            high = target
            if cap - candidate.used <= 8:
                break
    else:
        low = start
        for exponent in range(1, 8):
            target = min(0.95, start * 2**exponent)
            candidate = build(target)
            if candidate is not None and candidate.used <= cap:
                high = target
                break
            low = target

    for _ in range(8):
        feasible = [candidate for candidate in candidates if candidate.used <= cap]
        if low is None or high is None or any(cap - candidate.used <= 8 for candidate in feasible):
            break
        mid = math.sqrt(low * high)
        candidate = build(mid)
        if candidate is not None and candidate.used <= cap:
            high = mid
        else:
            low = mid

    feasible = [candidate for candidate in candidates if candidate.used <= cap]
    selected = min(feasible, key=lambda candidate: (-candidate.used, candidate.target), default=None)
    return selected, attempts


def construct_sandwich(native, work, trained, rounds, training, members, cap):
    directory = work / "sandwichedlbf-fixed"
    directory.mkdir()
    destination = directory / "sandwichedlbf_model.bin"
    start = perf_counter()
    output = native.invoke("construct_sandwich_fixed", work, trained / "xgboost_model.bin", rounds,
                           training.features, members.key, cap, SEED, destination, lock=True)
    elapsed = perf_counter() - start
    allocation = json.loads(output.strip().splitlines()[-1])
    used = destination.stat().st_size
    sizes = ("scorer_bytes", "metadata_bytes", "front_bytes", "backup_bytes")
    if used != allocation.pop("used_bytes") or used != sum(allocation[key] for key in sizes) or not 0 <= cap - used < 8:
        raise RuntimeError("Fixed-budget Sandwich did not consume its native bitmap capacity")
    return Candidate(None, directory, used, elapsed), allocation


def run_dataset(native, name, output, methods, previous_rows):
    dataset = BUILTIN_DATASETS[name]
    started = perf_counter()
    groups = workload(dataset, SEED, split="80-20")
    members, training, _, _, test = groups
    sample = timing_queries(dataset, members, test)
    metadata = workload_metadata(groups, sample)
    if metadata["sample_size"] != 960:
        raise RuntimeError("Expected a 960-key mixed timing workload")
    cap = metadata["members"] * BITS // 8
    header = dict(dataset=name, seed=SEED, split="80-20", bits_per_key=BITS,
                  budget_bytes=cap, query_repeats=9, query_mode=TIMING,
                  runtime="C++/Ubuntu WSL", accounting="native-model-file-bytes", **metadata)
    emit(event="dataset", **header, load_seconds=perf_counter() - started)

    def record(method, **fields):
        row = dict(method=method, **header, **fields)
        with output.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        emit(event="result", **row)

    with TemporaryDirectory(prefix=".native-work-", dir=output.parent) as temp:
        work = Path(temp)
        started = perf_counter()
        train = write_split(work, "training", members + training, dataset.features, len(members))
        member_files = write_split(work, "members", members, dataset.features, len(members))
        heldout = write_split(work, "heldout", test, dataset.features, 0)
        sample_keys = [key for key, _ in sample]
        timing = write_split(work, "timing", sample_keys, dataset.features, 0)
        data_prepare = perf_counter() - started
        trained = {}

        def get_trained(rounds):
            if rounds not in trained:
                directory = work / f"xgboost-{rounds}"
                started = perf_counter()
                native.invoke("train_xgboost", work, "-x", train.features, "-y", train.labels,
                              "-o", directory, "-d", 4, "-r", rounds, "-e", 0.3, lock=True)
                trained[rounds] = (directory, perf_counter() - started)
            return trained[rounds]

        for method in methods:
            previous = previous_rows.get((name, method), {})
            if previous.get("status") == "ok":
                continue
            variant = VARIANTS[method]
            direct = method == "Sandwich"
            config = dict(capacity_rule=DIRECT_RULE if direct else LAYOUT_RULE, data_prepare_seconds=data_prepare)
            attempts = []
            training_total = build_total = 0.0
            selected = selected_rounds = None
            round_options = (None,) if method == "Bloom" else BOOSTING_ROUNDS
            if direct:
                round_options = (SANDWICH_ROUNDS.get(name, BOOSTING_ROUNDS[0]),)
            if (method == "CLBF" and previous.get("status") == "infeasible-sweep"
                    and previous.get("scorer") == "XGBoost depth 4, 100 rounds, eta 0.3"
                    and previous["test_sha256"] == metadata["test_sha256"]
                    and previous["budget_bytes"] == cap and previous["split"] == "80-20"
                    and previous["seed"] == SEED and "xgboost_rounds" not in previous):
                # Start at the next prescribed count after the completed 100-round byte-only sweep.
                attempts.extend(dict(attempt, xgboost_rounds=100) for attempt in previous["capacity_attempts"])
                training_total = previous["train_seconds"]
                build_total = previous["capacity_search_seconds"]
                round_options = BOOSTING_ROUNDS[1:]

            error = None
            for rounds in round_options:
                inputs = ("-p", member_files.key, "-k", train.key, "-y", train.labels)
                if rounds is not None:
                    start = perf_counter()
                    try:
                        model, elapsed = get_trained(rounds)
                    except (OSError, RuntimeError, ValueError) as exc:
                        error = exc
                        training_total += perf_counter() - start
                        break
                    training_total += elapsed
                    inputs += ("-q", member_files.features, "-x", train.features, "-t", model, "-m", "xgboost")
                if method == "CLBF":
                    inputs += ("-l", 1.0, "-u", 0.0)
                    config.update(lambda_weight=1.0, mu_weight=0.0)
                start = perf_counter()
                if direct:
                    try:
                        picked, allocation = construct_sandwich(native, work, model, rounds, train, member_files, cap)
                    except (OSError, RuntimeError, ValueError) as exc:
                        error = exc
                        build_total += perf_counter() - start
                        break
                    config.update(construction_attempts=1, **allocation)
                    tries = ()
                else:
                    picked, tries = fit_budget(native, work, variant, inputs, cap, name, rounds=rounds)
                build_total += perf_counter() - start
                attempts.extend(dict(attempt, xgboost_rounds=rounds) for attempt in tries)
                if picked is not None:
                    selected, selected_rounds = picked, rounds
                    if rounds is not None:
                        config.update(scorer=f"XGBoost depth 4, {rounds} rounds, eta 0.3")
                    break

            if selected is None:
                sizes = [attempt["used_bytes"] for attempt in attempts if "used_bytes" in attempt]
                record(method, status="infeasible-sweep" if sizes and error is None else "error",
                       reason="No native model within the byte cap in the measured search"
                       if error is None else str(error)[-1200:],
                       smallest_used_bytes=min(sizes, default=None), train_seconds=training_total,
                       capacity_search_seconds=build_total, construction_seconds=0.0,
                       prep_seconds=training_total + build_total, capacity_attempts=attempts, **config)
                continue
            if selected.target is not None:
                config["target_fpr"] = selected.target
            config.update(used_bytes=selected.used,
                          xgboost_rounds=selected_rounds,
                          capacity_gap_bytes=cap-selected.used,
                          prep_seconds=training_total + (selected.seconds if direct else build_total),
                          capacity_search_seconds=0.0 if direct else build_total-selected.seconds,
                          construction_seconds=selected.seconds,
                          train_seconds=training_total, capacity_attempts=attempts)
            try:
                pos = read_native_result(native, work, variant, selected.directory, member_files, len(members), True)
                neg = read_native_result(native, work, variant, selected.directory, heldout, len(test), False)
                timing_output = native.invoke(f"{variant}_single_80_20", work,
                                              selected.directory / f"{variant}_model.bin", timing.key, timing.features,
                                              lock=variant != "bloom")
                measured = json.loads(timing_output.strip().splitlines()[-1])
                if measured.pop("query_sample") != len(sample) or len(measured["query_round_ns"]) != 9:
                    raise RuntimeError("Invalid size or repeat count from the single-query harness")
                fp, fn = neg["false_positives"], pos["false_negatives"]
                record(method, status="ok" if fn == 0 else "invalid", fp=fp, fn=fn, fpr=fp/len(test),
                       fnr=fn/len(members), timing_batch_agrees=True, **measured, **config)
            except (OSError, RuntimeError, ValueError) as error:
                record(method, status="error", reason=str(error)[-1400:], **config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=VARIANTS, default=tuple(VARIANTS))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("native-results.jsonl"))
    parser.add_argument("--resume", action="store_true", help="Skip already recorded successful method/dataset pairs")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and not args.resume:
        parser.error("Output exists; use a fresh path or --resume")
    previous_rows = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            previous_rows[(result["dataset"], result["method"])] = result
    native = NativeCLBF(ROOT / ".local-clbf/bin", "Ubuntu", 1)
    with threadpool_limits(limits=1):
        for name in args.dataset:
            if any(previous_rows.get((name, method), {}).get("status") != "ok" for method in args.methods):
                run_dataset(native, name, output, args.methods, previous_rows)


if __name__ == "__main__":
    main()
