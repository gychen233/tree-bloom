"""Offline boosted scorers with one eight-byte packed entry per tree node."""

import base64
from dataclasses import dataclass
import struct

import lightgbm as lgb
import numpy as np
from scipy.special import expit

try:
    from numba import njit
except ImportError:
    njit = None


_HEADER = struct.Struct("<II")
_FEATURE_MASK = 0x7FFF
_DEFAULT_LEFT = 0x8000
_LEAF = 0xFFFF


def _raw_prefixes(rows, roots, features, jumps, values, checkpoints):
    result = np.empty((len(checkpoints), len(rows)), dtype=np.float64)
    for i in range(len(rows)):
        score = 0.0
        checkpoint = 0
        for tree in range(checkpoints[-1]):
            node = np.int64(roots[tree])
            while features[node] != _LEAF:
                split = features[node]
                feature = rows[i, split & _FEATURE_MASK]
                goes_left = feature <= values[node] if not np.isnan(feature) else bool(split & _DEFAULT_LEFT)
                node += 1 if goes_left else jumps[node]
            score += np.float64(values[node])
            if tree + 1 == checkpoints[checkpoint]:
                result[checkpoint, i] = score
                checkpoint += 1
    return result


_compiled_prefixes = njit(_raw_prefixes) if njit is not None else None


def _raw_single(row, roots, features, jumps, values):
    score = 0.0
    for root in roots:
        node = np.int64(root)
        while features[node] != _LEAF:
            split = features[node]
            value = np.float32(row[split & _FEATURE_MASK])
            goes_left = value <= values[node] if not np.isnan(value) else bool(split & _DEFAULT_LEFT)
            node += 1 if goes_left else jumps[node]
        score += np.float64(values[node])
    return score


_compiled_single = njit(_raw_single) if njit is not None else None


def _vectorized_prefixes(rows, roots, features, jumps, values, checkpoints):
    result = np.empty((len(checkpoints), len(rows)), dtype=np.float64)
    score = np.zeros(len(rows), dtype=np.float64)
    checkpoint = 0
    for tree in range(checkpoints[-1]):
        nodes = np.full(len(rows), roots[tree], dtype=np.int64)
        active = np.flatnonzero(features[nodes] != _LEAF)
        while active.size:
            current = nodes[active]
            splits = features[current]
            values_at_split = rows[active, splits & _FEATURE_MASK]
            left = np.where(np.isnan(values_at_split), splits & _DEFAULT_LEFT, values_at_split <= values[current])
            nodes[active] += np.where(left, 1, jumps[current])
            active = active[features[nodes[active]] != _LEAF]
        score += values[nodes]
        if tree + 1 == checkpoints[checkpoint]:
            result[checkpoint] = score
            checkpoint += 1
    return result


@dataclass(frozen=True)
class PackedForest:
    """Preorder trees. A left child is adjacent, and the right child uses a relative jump."""

    feature_count: int
    roots: np.ndarray
    features: np.ndarray
    jumps: np.ndarray
    values: np.ndarray

    @classmethod
    def from_booster(cls, booster: lgb.Booster) -> "PackedForest":
        feature_count = booster.num_feature()
        if not 1 <= feature_count <= _FEATURE_MASK:
            raise ValueError("Too many features for the packed tree format")
        roots, features, jumps, values = [], [], [], []

        def append(node):
            index = len(values)
            if "leaf_value" in node:
                features.append(_LEAF)
                jumps.append(0)
                values.append(node["leaf_value"])
                return
            if node["decision_type"] != "<=" or node["missing_type"] not in {"None", "NaN"}:
                raise ValueError("Packed trees expect numeric splits and ordinary missing values")
            split = node["split_feature"]
            if node["default_left"]:
                split |= _DEFAULT_LEFT
            features.append(split)
            jumps.append(0)
            # Quantize downward so the original threshold makes the same decision for float32 inputs.
            threshold = node["threshold"]
            quantized = np.float32(threshold)
            if float(quantized) > threshold:
                quantized = np.nextafter(quantized, np.float32(-np.inf))
            values.append(quantized)
            append(node["left_child"])
            jumps[index] = len(values) - index
            if jumps[index] > np.iinfo(np.uint16).max:
                raise ValueError("A packed tree's jump exceeded 16 bits")
            append(node["right_child"])

        for tree in booster.dump_model()["tree_info"]:
            roots.append(len(values))
            append(tree["tree_structure"])
        return cls(feature_count, np.asarray(roots, dtype="<u4"), np.asarray(features, dtype="<u2"),
                   np.asarray(jumps, dtype="<u2"), np.asarray(values, dtype="<f4"))

    def predict_prefixes(self, rows: np.ndarray, checkpoints: tuple[int, ...]) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float32)
        checkpoints = np.asarray(checkpoints, dtype=np.int64)
        if rows.ndim != 2 or rows.shape[1] != self.feature_count:
            raise ValueError(f"Packed scorer expects {self.feature_count} numeric features")
        if (not len(checkpoints) or checkpoints[0] < 1 or checkpoints[-1] > len(self.roots)
                or np.any(np.diff(checkpoints) <= 0)):
            raise ValueError("Invalid packed scorer checkpoints")
        evaluate = _compiled_prefixes if _compiled_prefixes is not None else _vectorized_prefixes
        scores = evaluate(rows, self.roots, self.features, self.jumps, self.values, checkpoints)
        return expit(scores, out=scores)

    def pack(self, rounds: int) -> bytes:
        if not 1 <= rounds <= len(self.roots):
            raise ValueError("Invalid packed scorer tree count")
        limit = int(self.roots[rounds]) if rounds < len(self.roots) else len(self.values)
        return b"".join((_HEADER.pack(rounds, self.feature_count), self.roots[:rounds].tobytes(),
                         self.features[:limit].tobytes(), self.jumps[:limit].tobytes(),
                         self.values[:limit].tobytes()))

    @classmethod
    def unpack(cls, payload: bytes) -> "PackedForest":
        if len(payload) < _HEADER.size:
            raise ValueError("Invalid packed scorer header")
        rounds, width = _HEADER.unpack_from(payload)
        start = _HEADER.size + 4 * rounds
        size = len(payload) - start
        if not rounds or not 1 <= width <= _FEATURE_MASK or size < 8 or size % 8:
            raise ValueError("Invalid packed scorer size")
        count = size // 8
        roots = np.frombuffer(payload, dtype="<u4", count=rounds, offset=_HEADER.size)
        features = np.frombuffer(payload, dtype="<u2", count=count, offset=start)
        jumps = np.frombuffer(payload, dtype="<u2", count=count, offset=start + 2 * count)
        values = np.frombuffer(payload, dtype="<f4", count=count, offset=start + 4 * count)
        ends = np.r_[roots[1:], count]
        if roots[0] or np.any(roots >= ends):
            raise ValueError("Invalid packed scorer roots")
        for root, end in zip(roots, ends, strict=True):
            nodes = np.flatnonzero(features[root:end] != _LEAF) + root
            if (np.any((features[nodes] & _FEATURE_MASK) >= width) or np.any(jumps[nodes] < 2)
                    or np.any(nodes + jumps[nodes] >= end)):
                raise ValueError("Invalid packed scorer split")
        return cls(width, roots, features, jumps, values)


def load_compact_model(model: dict):
    forest = PackedForest.unpack(base64.b64decode(model["payload"], validate=True))

    def predict(features) -> float:
        rows = np.asarray(features, dtype=np.float32)[None, :]
        return float(forest.predict_prefixes(rows, (len(forest.roots),))[0, 0])

    checkpoints = np.asarray([len(forest.roots)], dtype=np.int64)
    evaluate = _compiled_prefixes if _compiled_prefixes is not None else _vectorized_prefixes

    def fast_predict(features) -> float:
        rows = np.asarray(features, dtype=np.float32)[None, :]
        if rows.ndim != 2 or rows.shape[1] != forest.feature_count:
            raise ValueError(f"Packed scorer expects {forest.feature_count} numeric features")
        scores = evaluate(rows, forest.roots, forest.features, forest.jumps, forest.values, checkpoints)
        return float(expit(scores, out=scores)[0, 0])

    predict.fast_predict = fast_predict
    if _compiled_single is not None:
        def raw_predict(features) -> float:
            row = np.asarray(features, dtype=np.float32)
            if row.ndim != 1 or len(row) != forest.feature_count:
                raise ValueError(f"Packed scorer expects {forest.feature_count} numeric features")
            return _compiled_single(row, forest.roots, forest.features, forest.jumps, forest.values)

        predict.raw_predict = raw_predict
    return predict
