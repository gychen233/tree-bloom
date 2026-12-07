"""Measure the serialized Tree-Bloom filter on the shared workload."""

import base64

from bloom_filters import BloomFilter
from bloom_node_filters import load_node_tree


def _load_query(state):
    if state.get("kind") == "node-bloom-tree":
        return load_node_tree(state, None)
    front, = state["fronts"]
    data = base64.b64decode(front["bitmap"], validate=True)
    bloom = BloomFilter(len(data), 0, hash_person=front["person"].encode("ascii"))
    bloom.bits[:] = data
    bloom.hash_count = front["probes"]
    terminal = bloom.fast_contains
    return lambda key, features=None: terminal(key)


def _measure(selected, dataset, members, test, budget):
    state = selected.export()
    online = _load_query(state)

    def accepted(keys):
        if selected.model is None:
            return sum(online(key) for key in keys)
        return sum(online(key, dataset.features(key)) for key in keys)

    fn = len(members) - accepted(members)
    if fn or state["packed_bytes"] > budget:
        raise RuntimeError("Node Bloom tree violated membership or space budget")
    return state, online, accepted(test), fn
