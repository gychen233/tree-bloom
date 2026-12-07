"""Train routing trees by estimated Bloom error under a space budget."""

import base64
from dataclasses import dataclass
from itertools import product
import math
import struct
from typing import NamedTuple

import numpy as np
from numba import njit

_NODE = struct.Struct("<hdHH")
_BITS_COST = math.log(2) ** 2


@dataclass
class Node:
    rows: np.ndarray
    members: int
    queries: int
    splits: tuple = ()
    feature: int = -1
    threshold: float = 0.0
    left: int = 0
    right: int = 0
    category_splits: tuple = ()
    category_mask: tuple | None = None


class SplitCosts(NamedTuple):
    values: tuple[np.ndarray, ...]
    lowest_rate: float


def _allocation(members, queries, capacity):
    """Continuous allocation in units of (log 2)^2 bits."""
    active = members != 0
    counts = members[active]
    demand = queries[active] + counts * (0.5 / members.sum())
    rate = np.log(demand / counts)
    high = float(rate.max())
    low = float(rate.min()) - capacity / counts.min() - 1
    for _ in range(40):
        middle = (low + high) / 2
        total = np.dot(counts, np.maximum(0, rate - middle))
        if total > capacity:
            low = middle
        else:
            high = middle
    amount = np.zeros(len(members))
    amount[active] = counts * np.maximum(0, rate - high)
    return amount


def _split_terms(p, q, total_members, total_queries, prior):
    """Cache the quantities that depend on the split, rather than its current budget."""
    other_p = total_members - p
    q = q + prior * p
    other_q = total_queries + prior * total_members - q
    left_count, right_count = np.maximum(p, 1), np.maximum(other_p, 1)
    left_rate = np.log(np.maximum(q, 1e-12) / left_count)
    right_rate = np.log(np.maximum(other_q, 1e-12) / right_count)
    weighted_rate = p * left_rate + other_p * right_rate
    values = q, other_q, left_count, right_count, left_rate, right_rate, weighted_rate, p == 0, other_p == 0
    return SplitCosts(values, float(weighted_rate.min()))


def _split_errors(terms, total_members, amount, current, best_gain):
    """Score splits that can still improve the best gain."""
    # Allowing negative child allocations gives a lower bound on the error.
    limit = current - best_gain + 1e-10 * max(1.0, current)
    if not (limit >= 0 and total_members * math.exp((terms.lowest_rate - amount) / total_members) <= limit):
        return None
    q, other_q, left_count, right_count, left_rate, right_rate, weighted_rate, empty_left, empty_right = terms.values
    level = (weighted_rate - amount) / total_members
    shared = total_members * np.exp(level)
    left_only = q * np.exp(-amount / left_count) + other_q
    right_only = q + other_q * np.exp(-amount / right_count)
    optimum = np.where(level >= right_rate, left_only, np.where(level >= left_rate, right_only, shared))
    keep = np.exp(-amount / total_members)
    return np.where(empty_left, other_q * keep, np.where(empty_right, q * keep, optimum))


@njit(cache=True)
def _histograms(rows, labels, bins, width):
    counts = np.zeros((2, bins.shape[1], width), dtype=np.int64)
    for row in rows:
        side = 0 if labels[row] else 1
        for feature in range(bins.shape[1]):
            counts[side, feature, bins[row, feature]] += 1
    return counts


def _node(rows, labels, bins, valid_bins, categories, prior):
    is_member = labels[rows]
    positive, negative = rows[is_member], rows[~is_member]
    member_count, query_count = len(positive), len(negative)
    if len(rows) < 48 or not member_count or not query_count:
        return Node(rows, member_count, query_count)
    splits = ()
    positives, negatives = _histograms(rows, labels, bins, valid_bins.shape[1]).cumsum(axis=2)
    mass = positives + negatives
    eligible = valid_bins & (mass >= 24) & (mass <= len(rows) - 24)
    columns, thresholds = np.nonzero(eligible)
    if len(columns):
        starts = np.r_[0, np.flatnonzero(columns[1:] != columns[:-1]) + 1]
        terms = _split_terms(positives[eligible], negatives[eligible], member_count, query_count, prior)
        splits = columns[starts], np.r_[starts, len(columns)], thresholds, terms
    category_splits = []
    for feature, offset, width, ids in categories:
        p = np.bincount(ids[positive], minlength=width)
        q = np.bincount(ids[negative], minlength=width)
        observed = np.flatnonzero(p + q)
        if len(observed) < 4 or len(observed) * 3 > len(rows):
            continue
        # Estimate category preference with shrinkage towards this node's class mix.
        preference = (p[observed] + 4 * (member_count / len(rows))) / (p[observed] + q[observed] + 4)
        ordered = observed[np.argsort(preference, kind="stable")]
        cumulative_p, cumulative_q = p[ordered].cumsum(), q[ordered].cumsum()
        mass = cumulative_p + cumulative_q
        positions = np.unique(np.searchsorted(mass, np.linspace(24, len(rows) - 24, 24)))
        positions = positions[(mass[positions] >= 24) & (mass[positions] <= len(rows) - 24)]
        if len(positions):
            terms = _split_terms(cumulative_p[positions], cumulative_q[positions], member_count, query_count, prior)
            category_splits.append((feature, offset, width, ids, ordered, positions, terms))
    return Node(rows, member_count, query_count, splits, category_splits=tuple(category_splits))


def _pack(nodes, member_count, query_count):
    def record(node):
        if node.feature >= 0:
            return _NODE.pack(node.feature, node.threshold, node.left, node.right)
        p = node.members / member_count
        q = node.queries / query_count
        return _NODE.pack(-1, p / (p + q), 0, 0)

    packed = b"".join(map(record, nodes))
    categories = {str(index): (offset, base64.b64encode(mask).decode("ascii"))
                  for index, node in enumerate(nodes) if node.category_mask is not None
                  for offset, mask in (node.category_mask,)}
    size = len(packed) + sum(14 + len(node.category_mask[1]) for node in nodes if node.category_mask is not None)
    model = {"kind": "bloom-routing-tree", "tree": base64.b64encode(packed).decode("ascii")}
    if categories:
        model["categories"] = categories
    return model, size


def _records(model):
    payload = base64.b64decode(model["tree"], validate=True)
    if not payload or len(payload) % _NODE.size:
        raise ValueError("Invalid Bloom routing tree")
    nodes = tuple(_NODE.iter_unpack(payload))
    for i, (feature, threshold, left, right) in enumerate(nodes):
        if not math.isfinite(threshold) or (feature >= 0 and not (i < left < len(nodes) and i < right < len(nodes))):
            raise ValueError("Invalid Bloom routing tree node")
    return nodes


def _masks(model, count):
    masks = {}
    for key, (offset, encoded) in model.get("categories", {}).items():
        index = int(key)
        mask = base64.b64decode(encoded, validate=True)
        if index < 0 or index >= count or not mask:
            raise ValueError("Invalid Bloom routing category node")
        masks[index] = int(offset), mask
    return masks


def _predict_batch(features, nodes, categories, *, leaf_ids=False):
    scores = np.empty(len(features), dtype=np.int32 if leaf_ids else float)
    stack = [(0, np.arange(len(features)))]
    while stack:
        node, rows = stack.pop()
        feature, value, left, right = nodes[node]
        if feature < 0:
            scores[rows] = node if leaf_ids else value
            continue
        if node not in categories:
            branch = features[rows, feature] < value
        else:
            offset, mask = categories[node]
            incoming = features[rows, feature]
            index = incoming.astype(np.int64) - offset
            valid = (index >= 0) & (index < len(mask) * 8) & (incoming == index + offset)
            branch = np.zeros(len(rows), dtype=bool)
            data = np.frombuffer(mask, dtype=np.uint8)
            present = index[valid]
            branch[valid] = (data[present >> 3] & (1 << (present & 7))) != 0
        stack.append((right, rows[~branch]))
        stack.append((left, rows[branch]))
    return scores


def routing_features(dataset, keys):
    return np.asarray([dataset.features(key) for key in keys], dtype=np.float64)


def _entropy_trees(features, labels, max_leaves, seed):
    from sklearn.tree import DecisionTreeClassifier

    limits = tuple(dict.fromkeys(min(max_leaves, size) for size in (8, 24, 64)))
    trainer = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=limits[-1],
                                     min_samples_leaf=12, random_state=seed)
    fitted = trainer.fit(features, labels).tree_
    if fitted.node_count == 1:
        return
    for count in dict.fromkeys(min(fitted.node_count, 2 * limit - 1) for limit in limits):
        # Best-first growth appends each split's two children together.
        nodes = []
        for index in range(count):
            negative, positive = fitted.value[index, 0]
            total = int(fitted.n_node_samples[index])
            positive = round(total * positive / (positive + negative))
            left, right = int(fitted.children_left[index]), int(fitted.children_right[index])
            node = Node(np.empty(0, dtype=int), positive, total - positive)
            if 0 <= left < count and right < count:
                node.feature = int(fitted.feature[index])
                node.threshold = float(np.nextafter(fitted.threshold[index], np.inf))
                node.left, node.right = left, right
            nodes.append(node)
        yield f"bloom-tree-entropy-{(count + 1) // 2}", nodes


def train_routing_models(dataset, members, training, budgets, seed, *, categorical=False, max_leaves=16,
                         entropy=False, max_model_bytes=None):
    """Fit distinct tree models using only members and training queries."""
    rng = np.random.default_rng(seed)
    use = [rng.choice(len(keys), min(100_000, len(keys)), replace=False) for keys in (members, training)]
    training_features = routing_features(dataset, [members[i] for i in use[0]] + [training[i] for i in use[1]])
    member_count, query_count = map(len, use)
    if not 1 <= training_features.shape[1] <= 32767:
        return []
    labels = np.arange(len(training_features)) < member_count
    grid = np.r_[np.linspace(.0, 1., 33), .001, .005, .995, .999]
    cuts = [np.unique(np.quantile(values, grid)) for values in training_features.T]
    cut_counts = np.asarray([len(thresholds) for thresholds in cuts])
    valid_bins = np.arange(cut_counts.max() + 1) < cut_counts[:, None]
    bins = np.column_stack([np.searchsorted(thresholds, values, side="right")
                            for thresholds, values in zip(cuts, training_features.T, strict=True)]).astype(np.uint8)
    models = {}

    def save(name, nodes):
        model, size = _pack(nodes, member_count, query_count)
        if max_model_bytes is not None and size > max_model_bytes:
            return
        identity = model["tree"], tuple(model.get("categories", {}).items())
        models.setdefault(identity, (name, model, size))

    snapshots = {2 ** power for power in range(2, max_leaves.bit_length())}
    prior = 0.5 / member_count
    categories = []
    for index, values in enumerate(training_features.T if categorical else ()):
        if len(categories) == 2:
            break
        if (np.any(values != np.floor(values)) or np.any(np.abs(values) >= 2**53)
                or values.max() - values.min() > 500_000):
            continue
        if not 24 <= len(np.unique(values)) <= len(values) // 4:
            continue
        offset = int(values.min())
        ids = values.astype(np.int64) - offset
        categories.append((index, offset, int(ids.max()) + 1, ids))
    model_cost = 8 * _BITS_COST * member_count / len(members)
    split_modes = (False, True) if categorical == "auto" and categories else (bool(categories),)
    for use_categories, bits in product(split_modes, dict.fromkeys(budgets)):
        capacity = member_count * bits * _BITS_COST
        active_categories = categories if use_categories else ()
        nodes = [_node(np.arange(len(labels)), labels, bins, valid_bins, active_categories, prior)]
        leaves = [0]
        mask_bytes = 0
        size_limited = False
        prefix = f"bloom-tree-{'id-' if categorical == 'auto' and use_categories else ''}{bits}b"
        while len(leaves) < max_leaves:
            allocation = _allocation(np.array([nodes[i].members for i in leaves]),
                                     np.array([nodes[i].queries for i in leaves]), capacity - mask_bytes * model_cost)
            best = None
            best_gain = 0.01
            for i, amount in zip(leaves, allocation, strict=True):
                leaf = nodes[i]
                if not leaf.members or not leaf.queries:
                    continue
                current = (leaf.queries + prior * leaf.members) * math.exp(-amount / leaf.members)
                if leaf.splits:
                    features, bounds, indexes, terms = leaf.splits
                    errors = _split_errors(terms, leaf.members, amount, current, best_gain)
                    if errors is not None:
                        gains = current - np.minimum.reduceat(errors, bounds[:-1])
                        column = int(gains.argmax())
                        improvement = gains[column]
                        if improvement > best_gain:
                            start, stop = bounds[column:column + 2]
                            position = start + errors[start:stop].argmin()
                            best_gain = improvement
                            best = i, int(features[column]), int(indexes[position]), None
                for feature, offset, width, ids, ordered, positions, terms in leaf.category_splits:
                    cost = (14 + (width + 7) // 8) * model_cost
                    if amount < cost:
                        continue
                    errors = _split_errors(terms, leaf.members, amount - cost, current, best_gain)
                    if errors is None:
                        continue
                    position = int(errors.argmin())
                    improvement = current - errors[position]
                    if improvement > best_gain:
                        best_gain = improvement
                        best = i, feature, 0, (offset, width, ids, ordered[:positions[position] + 1])
            if best is None:
                break
            i, feature, index, category = best
            category_bytes = 0 if category is None else 14 + (category[1] + 7) // 8
            size = _NODE.size * (len(nodes) + 2) + mask_bytes + category_bytes
            if max_model_bytes is not None and size > max_model_bytes:
                # Every descendant snapshot would be larger than this one.
                size_limited = True
                break
            leaf = nodes[i]
            leaf.feature = feature
            if category is None:
                mask = bins[leaf.rows, feature] <= index
                leaf.threshold = float(cuts[feature][index])
            else:
                offset, width, ids, left = category
                included = np.zeros(width, dtype=bool)
                included[left] = True
                mask = included[ids[leaf.rows]]
                packed = np.packbits(included, bitorder="little").tobytes()
                leaf.category_mask = offset, packed
                mask_bytes += category_bytes
            leaf.left, leaf.right = len(nodes), len(nodes) + 1
            nodes.extend(_node(leaf.rows[branch], labels, bins, valid_bins, active_categories, prior)
                         for branch in (mask, ~mask))
            leaf.rows, leaf.splits, leaf.category_splits = np.empty(0, dtype=int), (), ()
            leaves.remove(i)
            leaves.extend((leaf.left, leaf.right))
            if len(leaves) in snapshots:
                save(f"{prefix}-{len(leaves)}", nodes)
        if not size_limited and len(leaves) > 1 and len(leaves) not in snapshots:
            save(f"{prefix}-{len(leaves)}", nodes)
    if entropy:
        for name, nodes in _entropy_trees(training_features, labels, max_leaves, seed):
            save(name, nodes)
    return list(models.values())
