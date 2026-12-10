"""Bloom filters for exact string keys and approximate membership queries."""

import base64
from collections.abc import Callable, Iterable, Iterator, Sequence
import hashlib
import math
import struct


class BloomFilter:
    """A packed bit array with one hash digest per query."""

    HASH_COUNT_BYTES = 4

    def __init__(self, byte_size: int, expected_keys: int, *, hash_person: bytes = b"") -> None:
        self.hash_count = self.choose_hash_count(byte_size, expected_keys)
        self.bits = bytearray(byte_size)
        self.bit_count = byte_size * 8
        self.key_count = 0
        self.hash_person = hash_person

    @staticmethod
    def choose_hash_count(byte_size: int, key_count: int) -> int:
        if byte_size < 1 or key_count < 0:
            raise ValueError("Bloom filter needs a positive byte size and a nonnegative key count")
        if key_count == 0:
            return 1
        return min(64, max(1, round(math.log(2) * 8 * byte_size / key_count)))

    @classmethod
    def estimated_fpr(cls, byte_size: int, key_count: int) -> float:
        probes = cls.choose_hash_count(byte_size, key_count)
        filled_fraction = -math.expm1(-probes * key_count / (8 * byte_size))
        return filled_fraction**probes

    def _positions(self, key: str) -> Iterator[int]:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16, person=self.hash_person).digest()
        start, step = struct.unpack("<QQ", digest)
        width = self.bit_count
        position = start % width
        stride = (step | 1) % width
        for _ in range(self.hash_count):
            yield position
            position += stride
            if position >= width:
                position -= width

    def add(self, key: str) -> None:
        for position in self._positions(key):
            self.bits[position >> 3] |= 1 << (position & 7)
        self.key_count += 1

    def export(self) -> dict:
        return {"probes": self.hash_count, "person": self.hash_person.decode("ascii"),
                "bitmap": base64.b64encode(self.bits).decode("ascii")}

    def __contains__(self, key: str) -> bool:
        for position in self._positions(key):
            if not self.bits[position >> 3] & (1 << (position & 7)):
                return False
        return True

    def fast_contains(self, key: str) -> bool:
        """Check the same probes without a generator or a modulus per probe."""
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16, person=self.hash_person).digest()
        start, step = struct.unpack("<QQ", digest)
        remaining = self.hash_count - 1
        if remaining < 0:
            return True

        width = self.bit_count
        bits = self.bits
        position = start % width
        if not bits[position >> 3] & (1 << (position & 7)):
            return False

        # Reducing the step once keeps the incremental position below twice the width.
        stride = (step | 1) % width
        for _ in range(remaining):
            position += stride
            if position >= width:
                position -= width
            if not bits[position >> 3] & (1 << (position & 7)):
                return False
        return True


class LearnedBloomFilter:
    """Mitzenmacher §3.1. The backup holds every member below the score threshold."""

    THRESHOLD_BYTES = 8

    def __init__(
        self,
        score: Callable[[Sequence[str]], Iterable[float]],
        threshold: float,
        backup: BloomFilter,
    ) -> None:
        self.score = score
        self.threshold = threshold
        self.backup = backup

    @classmethod
    def build(
        cls,
        members: Sequence[str],
        score: Callable[[Sequence[str]], Iterable[float]],
        threshold: float,
        backup_bytes: int,
        *,
        member_scores: Iterable[float] | None = None,
    ) -> "LearnedBloomFilter":
        if member_scores is None:
            member_scores = score(members)
        missed_members = [
            key for key, value in zip(members, member_scores, strict=True) if value < threshold
        ]
        backup = BloomFilter(backup_bytes, len(missed_members))
        for key in missed_members:
            backup.add(key)
        return cls(score, threshold, backup)

    def contains_many(self, keys: Sequence[str]) -> Iterator[bool]:
        for key, value in zip(keys, self.score(keys), strict=True):
            yield value >= self.threshold or key in self.backup

    def __contains__(self, key: str) -> bool:
        return bool(next(self.contains_many((key,))))
