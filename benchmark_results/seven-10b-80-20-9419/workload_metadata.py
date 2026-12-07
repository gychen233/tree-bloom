"""Record the exact ordered held-out and query workloads for cross-checking."""

import hashlib
import struct


def _key_digest(keys):
    digest = hashlib.sha256()
    for key in keys:
        encoded = key.encode("utf-8")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
    return digest.hexdigest()


def workload_metadata(groups, query_sample):
    members, training, _, _, test = groups
    return {
        "members": len(set(members)),
        "member_observations": len(members),
        "train": len(training),
        "test": len(test),
        "sample_size": len(query_sample),
        "test_sha256": _key_digest(test),
        "sample_sha256": _key_digest(key for key, _ in query_sample),
    }
