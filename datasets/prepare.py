"""Download or generate the benchmark inputs and verify their original bytes."""

import argparse
import hashlib
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parent
DOWNLOADS = {
    "ada_bf_urls/URL_data_features_all.csv": (
        "https://raw.githubusercontent.com/RaimondiD/LBF_ADABF_experiment/"
        "de7f87c900cf57f4174f2de44df8903e463e0919/Datasets/URL_data_features_all.csv",
        "50f253fdfabaa8f4cbe97327e6406b625380a348b7386b1e79ced0cb71a7b57a",
    ),
    "ember2017/ember_dataset.tar.bz2": (
        "https://ember.elastic.co/ember_dataset.tar.bz2",
        "a5603de2f34f02ab6e21df7a0f97ec4ac84ddc65caee33fb610093dd6f9e1df9",
    ),
}
KAGGLE_FILE = "fast_plbf_urls/malicious_phish.csv"
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/sid321axn/malicious-urls-dataset?datasetVersionNumber=1"
CHECKSUMS = {
    **{name: digest for name, (_, digest) in DOWNLOADS.items()},
    KAGGLE_FILE: "d83ce942075dd63ed4d11560cfdcd9d512caa3d680e292f22cab484e8f074d01",
    "random_uint64/keys.txt": "5d4abfcc48ef53217f3341f3f51ce2279b330511437806444e51ed306907f4ce",
    "random_uint64/nonkeys.txt": "a1b271ac4bc1e08d9dba5e7ed1b73048015f62e24c0bc4be5282d292a9299ce3",
}
RANDOM_FILES = ("random_uint64/keys.txt", "random_uint64/nonkeys.txt")


def verify(path, relative):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != CHECKSUMS[relative]:
        raise ValueError(f"SHA-256 mismatch for {path}; expected {CHECKSUMS[relative]}, got {digest}")


def prepare_file(relative, write):
    target = ROOT / relative
    if target.exists():
        verify(target, relative)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {relative}", flush=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        partial = Path(staging) / target.name
        write(partial)
        verify(partial, relative)
        if target.exists():
            verify(target, relative)
        else:
            partial.replace(target)


def download(url, target):
    request = Request(url, headers={"User-Agent": "bloom-benchmark-reproduction/1.0"})
    with urlopen(request, timeout=60) as source, target.open("wb") as out:
        shutil.copyfileobj(source, out, length=1 << 20)


def copy_kaggle_file(archive, target):
    with ZipFile(archive) as zipped, zipped.open("malicious_phish.csv") as source, target.open("wb") as out:
        shutil.copyfileobj(source, out, length=1 << 20)


def prepare_kaggle(target, archive):
    if archive is None:
        archive = target.with_suffix(".zip")
        download(KAGGLE_URL, archive)
    copy_kaggle_file(archive, target)


def generate_random_files():
    if all((ROOT / relative).is_file() for relative in RANDOM_FILES):
        return
    rng = random.Random(42)
    seen = set()
    for relative in RANDOM_FILES:
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as staging:
            partial = Path(staging) / target.name
            with partial.open("w", encoding="ascii", newline="\n") as out:
                stop = len(seen) + 1_000_000
                while len(seen) < stop:
                    value = rng.getrandbits(64)
                    if value not in seen:
                        seen.add(value)
                        out.write(f"{value}\n")
            verify(partial, relative)
            if not target.exists():
                partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-zip", type=Path, help="Archive downloaded from the Malicious URLs dataset page")
    parser.add_argument("--check", action="store_true", help="Verify local input files without downloading")
    args = parser.parse_args()
    try:
        if not args.check:
            prepare_file(KAGGLE_FILE, lambda target: prepare_kaggle(target, args.kaggle_zip))
            for relative, (url, _) in DOWNLOADS.items():
                prepare_file(relative, lambda target: download(url, target))
            generate_random_files()
        for relative in CHECKSUMS:
            verify(ROOT / relative, relative)
        print(f"Verified {len(CHECKSUMS)} benchmark files.")
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
