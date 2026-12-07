"""Search a single decision tree of ordinary Blooms and a plain Bloom fallback."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain, repeat

from bloom_bitmap_builder import BitmapBuilder
from bloom_filters import BloomFilter
from bloom_node_filters import NodeLayout, node_finalists
from bloom_tree_scores import routing_features, train_routing_models


@dataclass
class Candidate:
    contains: Callable
    export: Callable[[], dict]
    expected_fp: float
    model: str | None = None
    gate_count: int = 0
    internal_blooms: tuple[tuple[int, int], ...] = ()


def _ordinary_bloom(builder, budget):
    size = budget - BloomFilter.HASH_COUNT_BYTES
    if size <= 0:
        raise ValueError("Not enough bytes for a Bloom bitmap and its metadata")
    # Retain the original hash stream and bundle format for ordinary Bloom.
    bloom = BloomFilter(size, len(builder.members), hash_person=b"cascade-0")
    builder.fill(bloom)
    probe = bloom.fast_contains

    def contains(key, features=None):
        return probe(key)

    def export():
        return {"stages": (), "models": {}, "fronts": [bloom.export()], "leaves": [], "packed_bytes": budget}

    # With no tree gates, the plain Bloom wins any equal-FP tie before the estimate is compared.
    return Candidate(contains, export, 0.0)


class NodeBloomSearch:
    def __init__(self, dataset, groups, budgets, seed, *, max_leaves):
        self.members, training, design, selection, _ = groups
        budgets = tuple(budgets)
        max_model_bytes = max(budgets) * len(set(self.members)) // 8 if budgets else None
        models = train_routing_models(
            dataset, self.members, training, budgets, seed, categorical="auto", max_leaves=max_leaves, entropy=True,
            max_model_bytes=max_model_bytes,
        )
        self.trees = []
        if models:
            matrices = [routing_features(dataset, keys) for keys in (self.members, design)]
            self.trees = [NodeLayout(*model, *matrices) for model in models]
        features = map(dataset.features, selection) if self.trees else repeat(None, len(selection))
        self.selection = list(zip(selection, features, strict=True))

    def _tree_candidates(self, budget, builder):
        for plan in node_finalists(self.trees, budget):
            fitted = plan.tree.build(builder, plan.sizes)
            internal = tuple((node, len(bitmap.bits)) for node, bitmap in fitted.gates if plan.tree.inner_nodes[node])
            yield Candidate(fitted.contains, fitted.export, plan.expected_fp, model=plan.tree.name,
                            gate_count=len(fitted.gates), internal_blooms=internal)

    def choose(self, budget, meets_latency):
        builder = BitmapBuilder(self.members)
        ordinary = _ordinary_bloom(builder, budget)
        best, best_rank = ordinary, None
        for candidate in chain((ordinary,), self._tree_candidates(budget, builder)):
            lookup = candidate.contains
            fp = sum(lookup(key, features) for key, features in self.selection)
            rank = fp, candidate.gate_count, candidate.expected_fp
            if (best_rank is None or rank < best_rank) and meets_latency(lookup):
                best, best_rank = candidate, rank
        return best, best_rank is not None
