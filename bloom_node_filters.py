"""Packed ordinary Bloom filters on selected nodes of one learned tree."""

import base64
from functools import cached_property
import math
import struct
from typing import NamedTuple

import numpy as np
from numba import njit

from bloom_filters import BloomFilter
from bloom_tree_scores import _masks, _predict_batch, _records
from coldstart_dataset import lexical_features


# Node index, probe count and bitmap length. The hash salt follows from the index.
_GATE_BYTES = 2 + BloomFilter.HASH_COUNT_BYTES + 8


def _ranges(nodes):
    """Number leaves in traversal order so every subtree is a contiguous slice."""
    order = []
    starts = np.zeros(len(nodes), dtype=np.int32)
    ends = np.zeros_like(starts)

    def visit(index):
        starts[index] = len(order)
        feature, _, left, right = nodes[index]
        if feature < 0:
            order.append(index)
        else:
            visit(left)
            visit(right)
        ends[index] = len(order)

    visit(0)
    leaf_position = np.empty(len(nodes), dtype=np.int32)
    leaf_position[order] = np.arange(len(order))
    return order, leaf_position, starts, ends


@njit(cache=True)
def _rate(size, count):
    if size == 0:
        return 1.0
    probes = min(64, max(1, round(math.log(2.0) * 8 * size / count)))
    return (-math.expm1(-probes * count / (8 * size))) ** probes


@njit(cache=True)
def _allocate(available, counts, demand, starts, ends, permitted, resolution, opening_bits):
    """Buy bitmap increments where they remove the most estimated errors per byte."""
    sizes = np.zeros(len(counts), dtype=np.int64)
    rates = np.ones(len(counts))
    next_sizes = np.full(len(counts), -1, dtype=np.int64)
    next_rates = np.empty(len(counts))
    residual = demand.copy()
    prefix = np.empty(len(demand) + 1)
    prefix[0] = 0
    chunk = max(1, available // resolution)
    remaining = available
    while remaining:
        for leaf in range(len(demand)):
            prefix[leaf + 1] = prefix[leaf] + residual[leaf]
        best = -1
        best_gain = 0.0
        for node in range(len(counts)):
            if not permitted[node] or not counts[node] or not rates[node]:
                continue
            overhead = _GATE_BYTES if not sizes[node] else 0
            step = min(chunk, max(1, counts[node] // 8))
            # A few bits on a large scope leave almost every bit set. Compare a usable
            # opening allocation there before returning to fine-grained increments.
            if not sizes[node] and opening_bits:
                step = max(step, (opening_bits * counts[node] + 7) // 8)
            extra = min(remaining - overhead, step)
            if extra <= 0:
                continue
            next_size = sizes[node] + extra
            if next_size != next_sizes[node]:
                next_sizes[node] = next_size
                next_rates[node] = _rate(next_size, counts[node])
            rate = next_rates[node]
            query_mass = prefix[ends[node]] - prefix[starts[node]]
            gain = query_mass * (1 - rate / rates[node]) / (extra + overhead)
            if gain > best_gain:
                best, best_gain = node, gain
                best_extra, best_total, best_rate = extra, extra + overhead, rate
        if best < 0:
            break
        for index in range(starts[best], ends[best]):
            residual[index] *= best_rate / rates[best]
        rates[best] = best_rate
        sizes[best] += best_extra
        remaining -= best_total
    return sizes, residual.sum()


class Allocation(NamedTuple):
    expected_fp: float
    tree: "NodeLayout"
    sizes: np.ndarray
    has_inner_bloom: bool


class NodeLayout:
    def __init__(self, name, model, size, members, design):
        self.name = name
        self.model = model
        self.nodes = _records(model)
        self.masks = _masks(model, len(self.nodes))
        leaves, positions, self.starts, self.ends = _ranges(self.nodes)
        self.member_routes, design_routes = (
            positions[_predict_batch(features, self.nodes, self.masks, leaf_ids=True)] for features in (members, design)
        )
        leaf_counts = np.bincount(self.member_routes, minlength=len(leaves))
        self.offsets = np.r_[0, np.cumsum(leaf_counts)]
        self.counts = self.offsets[self.ends] - self.offsets[self.starts]
        self.empty = np.asarray(leaves)[leaf_counts == 0].tolist()
        # Two uint16 array lengths plus the indexes of the empty terminal nodes.
        self.fixed = size + 4 + 2 * len(self.empty)
        design_counts = np.bincount(design_routes, minlength=len(leaves))
        self.demand = np.where(leaf_counts, design_counts + 0.5 * leaf_counts / leaf_counts.sum(), 0.0)

        self.inner_nodes = np.asarray([feature >= 0 for feature, *_ in self.nodes])
        all_nodes = np.ones(len(self.nodes), dtype=bool)
        without_root = all_nodes.copy()
        without_root[0] = False
        root_and_leaves = ~self.inner_nodes
        root_and_leaves[0] = True
        self.allowed_nodes = all_nodes, without_root, root_and_leaves

    def allocations(self, budget, opening_bits, *, resolution=384):
        available = budget - self.fixed
        if available <= _GATE_BYTES:
            return ()
        plans = {}
        for allowed in self.allowed_nodes:
            sizes, estimate = _allocate(available, self.counts, self.demand, self.starts, self.ends, allowed,
                                        resolution, opening_bits)
            if sizes.any():
                has_inner = bool(((sizes[1:] > 0) & self.inner_nodes[1:]).any())
                plans[tuple(sizes)] = Allocation(estimate, self, sizes, has_inner)
        return plans.values()

    @cached_property
    def member_order(self):
        return np.argsort(self.member_routes, kind="stable")

    def build(self, builder, sizes):
        active = np.flatnonzero(sizes)
        if not len(active):
            raise ValueError("A tree layout needs at least one bitmap")
        gates = []
        for node in active:
            bitmap = BloomFilter(int(sizes[node]), int(self.counts[node]), hash_person=_salt(node))
            start, stop = self.offsets[self.starts[node]], self.offsets[self.ends[node]]
            builder.fill(bitmap, self.member_order[start:stop])
            gates.append((int(node), bitmap))
        return NodeBloomTree(self, gates)


def _salt(node):
    return b"tree-bloom" + struct.pack("<H", node)


def _bound_query(nodes, masks, queries, empty, input_schema=None):
    accept = [i not in empty for i in range(len(nodes))]
    tests = [(feature, value, left, right, queries.get(index), masks.get(index))
             for index, (feature, value, left, right) in enumerate(nodes)]
    lexical = input_schema is not None and not input_schema["feature_columns"]

    def contains(key, features=None):
        if features is None and not lexical:
            raise ValueError("Pass the numeric features provided at training time")
        node = 0
        while True:
            feature, value, left, right, gate, mask = tests[node]
            if gate is not None and not gate(key):
                return False
            if feature < 0:
                return accept[node]
            if features is None:
                features = lexical_features(key)
            incoming = float(features[feature])
            if mask is None:
                branch = incoming < value
            else:
                offset, data = mask
                index = int(incoming) - offset
                branch = (0 <= index < len(data) * 8 and incoming == index + offset
                          and data[index >> 3] & (1 << (index & 7)))
            node = left if branch else right

    return contains


def _shortlist(trees, budget, opening_bits):
    plans = sorted((plan for tree in trees for plan in tree.allocations(budget, opening_bits)),
                   key=lambda plan: plan.expected_fp)
    if not plans:
        return ()
    finalists = plans[:5]
    for needs_inner in (False, True):
        alternative = next((plan for plan in plans if plan.has_inner_bloom == needs_inner), None)
        if alternative is not None:
            finalists.append(alternative)
    finalists.extend([plan for plan in plans if "entropy" in plan.tree.name][:2])
    best = plans[0]
    refined = min(best.tree.allocations(budget, opening_bits, resolution=768),
                  key=lambda plan: plan.expected_fp, default=None)
    if refined is not None and refined.expected_fp < best.expected_fp:
        finalists.append(refined)
    return finalists


def node_finalists(trees, budget):
    """Compare bitmap allocations and build only distinct promising layouts."""
    seen = set()
    for opening_bits in (0, 1):
        for plan in _shortlist(trees, budget, opening_bits):
            identity = plan.tree, tuple(plan.sizes)
            if identity not in seen:
                seen.add(identity)
                yield plan


class NodeBloomTree:
    def __init__(self, layout, gates):
        self.layout = layout
        self.gates = gates
        queries = {node: bitmap.fast_contains for node, bitmap in gates}
        self.contains = _bound_query(layout.nodes, layout.masks, queries, set(layout.empty))

    def export(self):
        used_bytes = self.layout.fixed + sum(_GATE_BYTES + len(bitmap.bits) for _, bitmap in self.gates)
        return {"kind": "node-bloom-tree", "model": self.layout.model, "empty": self.layout.empty,
                "gates": [(node, bitmap.hash_count, base64.b64encode(bitmap.bits).decode("ascii"))
                          for node, bitmap in self.gates], "packed_bytes": used_bytes}


def load_node_tree(state, input_schema):
    model = state["model"]
    nodes = _records(model)
    groups = state.get("groups", [])
    leaves = ()
    if groups:
        leaves, *_ = _ranges(nodes)
        if len(groups) != len(leaves) or not all(type(group) is int and 0 <= group < len(leaves) for group in groups):
            raise ValueError("Invalid terminal Bloom groups")
    gate_count = len(nodes) + (max(groups) + 1 if groups else 0)
    queries = {}
    for index, probes, encoded in state["gates"]:
        data = base64.b64decode(encoded, validate=True)
        if not (0 <= index < gate_count and 1 <= probes <= 64 and data):
            raise ValueError("Invalid node Bloom")
        bitmap = BloomFilter(len(data), 0, hash_person=_salt(index))
        bitmap.hash_count = probes
        bitmap.bits[:] = data
        queries[index] = bitmap.fast_contains
    for leaf, group in zip(leaves, groups, strict=True):
        queries[leaf] = queries.get(len(nodes) + group)
    return _bound_query(nodes, _masks(model, len(nodes)), queries, set(state["empty"]), input_schema)
