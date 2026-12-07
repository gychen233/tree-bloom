"""Offline batched construction of ordinary Bloom bitmaps."""

from collections import OrderedDict
import hashlib
from itertools import islice

import numpy as np
from numba import njit


@njit(cache=True)
def _fill_bitmap(bits, hashes, probes):
    width = 8 * len(bits)
    modulus = np.uint64(width)
    for start, step in hashes:
        position = np.int64(start % modulus)
        stride = np.int64((step | np.uint64(1)) % modulus)
        for _ in range(probes):
            bits[position >> 3] |= 1 << (position & 7)
            position += stride
            if position >= width:
                position -= width


class BitmapBuilder:
    """Build ordinary Bloom bitmaps with a bounded, per-search hash cache."""

    def __init__(self, members, cache_bytes=96 << 20):
        self.members = members
        self._cache = OrderedDict()
        self._capacity = cache_bytes
        self._used = 0

    def _hashes(self, indexes, person):
        members = self.members
        rows = iter(indexes)
        hashes = np.empty((len(indexes), 2), dtype=np.uint64)
        for start in range(0, len(indexes), 16_384):
            data = b"".join(hashlib.blake2b(members[i].encode("utf-8"), digest_size=16, person=person).digest()
                            for i in islice(rows, 16_384))
            values = np.frombuffer(data, dtype="<u8").reshape(-1, 2)
            hashes[start:start + len(values)] = values
        return hashes

    def _scope_hashes(self, indexes, person):
        # The same members may be visited in a different order by another tree.
        indexes = np.sort(indexes)
        key = person, indexes.tobytes()
        hashes = self._cache.get(key)
        if hashes is not None:
            self._cache.move_to_end(key)
            return hashes

        hashes = self._hashes(indexes, person)
        size = len(key[1]) + hashes.nbytes
        if size <= self._capacity:
            while self._used + size > self._capacity:
                old_key, old_hashes = self._cache.popitem(last=False)
                self._used -= len(old_key[1]) + old_hashes.nbytes
            self._cache[key] = hashes
            self._used += size
        return hashes

    def fill(self, bitmap, indexes=None):
        rows = range(len(self.members)) if indexes is None else indexes
        if len(rows) < 512:
            for index in rows:
                bitmap.add(self.members[index])
            return

        if indexes is None:
            hashes = self._hashes(rows, bitmap.hash_person)
        else:
            hashes = self._scope_hashes(rows, bitmap.hash_person)
        _fill_bitmap(np.frombuffer(bitmap.bits, dtype=np.uint8), hashes, bitmap.hash_count)
        bitmap.key_count += len(rows)
