"""Measure elapsed time for preprocessed member and nonmember queries."""

from statistics import median
from time import perf_counter_ns

import numpy as np


def timing_queries(dataset, members, nonmembers):
    """Use one member for each nine nonmembers, spread across the given split."""
    positives = min(len(nonmembers) // 9, len(members), 96)
    if not positives:
        return [(key, dataset.features(key)) for key in nonmembers]
    member_indexes = np.linspace(0, len(members) - 1, positives, dtype=int)
    negative_indexes = np.linspace(0, len(nonmembers) - 1, 9 * positives, dtype=int).reshape(-1, 9)
    queries = []
    for member_index, group in zip(member_indexes, negative_indexes, strict=True):
        for key in (members[member_index], *(nonmembers[index] for index in group)):
            queries.append((key, dataset.features(key)))
    return queries


def compare_query_time(reference, trial, queries, *, repeats=5):
    """Warm both models and alternate timing order to reduce fixed-order bias."""
    methods = (reference.contains, trial.contains) if reference is not trial else (reference.contains,)
    for contains in methods:
        for key, features in queries:
            contains(key, features)
    samples = [[] for _ in methods]
    for iteration in range(repeats):
        order = range(len(methods)) if iteration % 2 == 0 else reversed(range(len(methods)))
        for index in order:
            contains = methods[index]
            start = perf_counter_ns()
            for key, features in queries:
                contains(key, features)
            samples[index].append((perf_counter_ns() - start) / len(queries))
    first = median(samples[0])
    return first, median(samples[1]) if len(samples) == 2 else first
