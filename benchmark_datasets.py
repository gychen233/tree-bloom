"""Load the benchmark datasets and expose the features available with each query."""

import csv
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import json
from pathlib import Path
import tarfile


class KeyWithFeatures(str):
    """A query key that carries a feature vector supplied by the caller."""

    __slots__ = ("features",)

    def __new__(cls, key: str, features: tuple[float, ...]) -> "KeyWithFeatures":
        instance = super().__new__(cls, key)
        instance.features = features
        return instance


def stored_features(key: str) -> tuple[float, ...]:
    if not isinstance(key, KeyWithFeatures):
        raise TypeError("This dataset requires features with the query key")
    return key.features


def url_features(url: str) -> tuple[int, ...]:
    scheme, separator, suffix = url.partition("://")
    address = suffix if separator else url
    host, _, path = address.partition("/")
    return (
        len(url),
        len(host),
        len(path),
        sum(character.isdigit() for character in url),
        int(bool(separator)),
        int(bool(separator) and scheme.lower() == "https"),
        host.count("."),
        *(url.count(character) for character in ".-_/=?&@%:"),
    )


def uint64_features(key: str) -> tuple[int, ...]:
    return tuple(int(key).to_bytes(8, "big"))


def fast_plbf_records(path: Path) -> Iterator[tuple[str, bool]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not rows.fieldnames or not {"url", "type"}.issubset(rows.fieldnames):
            raise ValueError("Expected the Fast PLBF CSV with url and type columns")
        for row in rows:
            url, label = row["url"], row["type"]
            if not url or label not in {"benign", "defacement", "malware", "phishing"}:
                raise ValueError(f"Invalid URL or label at CSV line {rows.line_num}")
            yield url, label != "benign"


def ada_bf_records(path: Path) -> Iterator[tuple[str, bool]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not rows.fieldnames or not {"data", "label"}.issubset(rows.fieldnames):
            raise ValueError("Expected the Ada-BF CSV with data, features and label columns")
        feature_names = [name for name in rows.fieldnames if name not in {"data", "label"}]
        for row in rows:
            url, label = row["data"], row["label"]
            if not url or label not in {"1", "-1"}:
                raise ValueError(f"Invalid URL or label at CSV line {rows.line_num}")
            features = tuple(float(row[name]) for name in feature_names)
            yield KeyWithFeatures(url, features), label == "1"


def random_records(path: Path) -> Iterator[tuple[str, bool]]:
    for name, member in (("keys.txt", True), ("nonkeys.txt", False)):
        with (path / name).open(encoding="ascii") as source:
            for line in source:
                value = int(line)
                if not 0 <= value < 2**64:
                    raise ValueError(f"Out-of-range uint64 in {name}")
                yield str(value), member


EMBER_GENERAL = (
    "size", "vsize", "has_debug", "exports", "imports", "has_relocations",
    "has_resources", "has_signature", "has_tls", "symbols",
)
EMBER_STRINGS = ("numstrings", "avlength", "printables", "entropy", "paths", "urls", "registry", "MZ")


def ember_records(path: Path) -> Iterator[tuple[str, bool]]:
    with tarfile.open(path, mode="r|bz2") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".jsonl"):
                continue
            print(f"Reading EMBER {member.name}", flush=True)
            with archive.extractfile(member) as source:
                for line in source:
                    row = json.loads(line)
                    if row["label"] == -1:
                        continue
                    features = tuple(row["general"][name] for name in EMBER_GENERAL) + tuple(
                        row["strings"][name] for name in EMBER_STRINGS
                    )
                    yield KeyWithFeatures(row["sha256"], features), row["label"] == 1


@dataclass(frozen=True)
class Dataset:
    path: Path
    records: Callable[[Path], Iterable[tuple[str, bool]]]
    features: Callable[[str], tuple[float, ...]]

    def load(self, path: Path, *, retain_member_variants: bool = False) -> tuple[list[str], list[str]]:
        members = {}
        variants = {}
        nonmembers = set()
        for key, member in self.records(path):
            if member:
                first = members.setdefault(key, key)
                if (retain_member_variants and isinstance(key, KeyWithFeatures)
                        and isinstance(first, KeyWithFeatures) and first.features != key.features):
                    variants.setdefault((key, key.features), key)
            else:
                nonmembers.add(key)
        # Positive labels take precedence when a key has conflicting labels.
        nonmembers.difference_update(members)
        return sorted(members) + [variants[identity] for identity in sorted(variants)], sorted(nonmembers)


DATA_DIR = Path(__file__).parent / "datasets"
DATASETS = {
    "fast-plbf": Dataset(DATA_DIR / "fast_plbf_urls/malicious_phish.csv", fast_plbf_records, url_features),
    "ada-bf": Dataset(DATA_DIR / "ada_bf_urls/URL_data_features_all.csv", ada_bf_records, stored_features),
    "random-uint64": Dataset(DATA_DIR / "random_uint64", random_records, uint64_features),
    "ember2017": Dataset(DATA_DIR / "ember2017/ember_dataset.tar.bz2", ember_records, stored_features),
}
