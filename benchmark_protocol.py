"""Prepare the shared 80/20 membership workload."""

import numpy as np


def workload(dataset, seed, *, split="80-20"):
    if split != "80-20":
        raise ValueError(f"Unknown workload split {split!r}")
    members, negatives = dataset.load(dataset.path, retain_member_variants=True)
    if not members or len(negatives) < 10:
        raise ValueError("Need at least one member and ten nonmembers for independent splits")
    np.random.default_rng(seed).shuffle(negatives)
    test_start = len(negatives) * 4 // 5
    development = negatives[:test_start]
    return members, development, development, development, negatives[test_start:]
