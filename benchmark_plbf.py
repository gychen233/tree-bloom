"""Locate the unmodified FastPLBF code and account for partition metadata."""

from pathlib import Path
import sys

from bloom_filters import BloomFilter


sys.path.insert(0, str(Path(__file__).parent / "third_party/FastPLBF/src"))

THRESHOLD_BYTES = 8
REGION_BYTES = 8 + BloomFilter.HASH_COUNT_BYTES + 1  # array length, probes, pass/reject flag
