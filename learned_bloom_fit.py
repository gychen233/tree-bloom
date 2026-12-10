"""Estimate fixed-budget layouts from the shared training scores."""

from dataclasses import dataclass

import numpy as np

from bloom_filters import BloomFilter


@dataclass(frozen=True)
class Layout:
    threshold: float
    front_bytes: int
    backup_bytes: int
    estimated_fpr: float


def _rate(byte_sizes, counts):
    """Vector form of the Bloom estimate, including its integer probe limits."""
    counts_per_bit = counts / (8 * byte_sizes)
    probes = np.clip(np.rint(np.log(2) * 8 * byte_sizes / np.maximum(counts, 1)), 1, 64)
    return (-np.expm1(-probes * counts_per_bit)) ** probes


def training_candidates(member_scores, nonmember_scores):
    """Count misses and false positives at every distinct score boundary."""
    members = np.sort(member_scores)
    nonmembers = np.sort(nonmember_scores)
    scores = np.union1d(members, nonmembers)
    thresholds = np.append(scores, np.nextafter(scores[-1], np.inf))
    missed = np.searchsorted(members, thresholds)
    q = (len(nonmembers) - np.searchsorted(nonmembers, thresholds)) / len(nonmembers)

    return thresholds, missed, q, len(members)


def choose_layout(candidates, bitmap_bytes, *, with_front=False):
    thresholds, missed, q, members = candidates
    if not with_front:
        estimates = q + (1 - q) * _rate(bitmap_bytes, missed)
        best = estimates.argmin()
        return Layout(float(thresholds[best]), 0, bitmap_bytes, float(estimates[best]))

    available = bitmap_bytes - BloomFilter.HASH_COUNT_BYTES
    if available < 2:
        raise ValueError("Sandwich needs room for two nonempty bitmaps")
    # Check the stationary split and both boundaries with the actual integer probe counts.
    interior = (missed > 0) & (missed < members) & (q > 0) & (q < 1)
    ideal = np.ones(len(thresholds))
    b, p = missed[interior], q[interior]
    ideal[interior] = b * np.log((members - b) * (1 - p) / (b * p)) / (8 * np.log(2)**2)
    ideal = np.clip(ideal, 1, available - 1)
    best = Layout(0, 0, 0, float("inf"))
    for back in (available - 1, 1, np.floor(ideal).astype(int), np.ceil(ideal).astype(int)):
        front = available - back
        estimates = _rate(front, members) * (q + (1 - q) * _rate(back, missed))
        index = estimates.argmin()
        if estimates[index] < best.estimated_fpr:
            size = int(np.broadcast_to(back, thresholds.shape)[index])
            best = Layout(float(thresholds[index]), available - size, size, float(estimates[index]))
    return best
