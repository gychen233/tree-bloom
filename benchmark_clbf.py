"""Invoke the author binaries and provide their native split format."""

from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def native_path(path: Path) -> str:
    path = path.resolve()
    if sys.platform != "win32":
        return str(path)
    if len(path.drive) != 2 or path.drive[1] != ":":
        raise ValueError(f"CLBF in WSL needs a local drive path: {path}")
    return "/mnt/" + path.drive[0].lower() + "/" + "/".join(path.parts[1:])


@dataclass(frozen=True)
class NativeCLBF:
    binaries: Path
    distro: str
    threads: int

    def invoke(self, program: str, directory: Path, *args, lock=False) -> str:
        binary = self.binaries / program
        if not binary.is_file():
            raise ValueError(f"Build the original executable first: {binary}")
        command = ["env", "-C", native_path(directory), f"OMP_NUM_THREADS={self.threads}", native_path(binary)]
        command.extend(native_path(value) if isinstance(value, Path) else str(value) for value in args)
        if lock:
            # The author executables use a fixed pathname for the training model in /tmp.
            command = ["flock", "/tmp/codex-clbf-xgboost.lock", *command]
        if sys.platform == "win32":
            command = ["wsl", "-d", self.distro, "--cd", native_path(ROOT), "--exec", *command]
        completed = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output = completed.stdout.decode("utf-8", errors="replace")
        if completed.returncode:
            raise RuntimeError(f"Author CLBF {program} returned {completed.returncode}\n{output}")
        return output


@dataclass(frozen=True)
class Split:
    key: Path
    features: Path
    labels: Path


def write_split(folder: Path, tag: str, keys, features, n_members: int) -> Split:
    import numpy as np

    paths = Split(*(folder / f"{tag}-{suffix}.bin" for suffix in ("keys", "features", "labels")))
    with paths.key.open("wb") as stream:
        stream.write(struct.pack("<Q", len(keys)))
        for key in keys:
            value = key.encode("utf-8")
            stream.write(struct.pack("<Q", len(value)))
            stream.write(value)
    matrix = np.asarray([features(key) for key in keys], dtype="<f4")
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError(f"CLBF needs a rectangular matrix of finite features for split {tag}")
    labels = np.zeros((len(keys), 1), dtype="<f4")
    labels[:n_members] = 1
    for path, data in ((paths.features, matrix), (paths.labels, labels)):
        with path.open("wb") as stream:
            stream.write(struct.pack("<QQ", *data.shape))
            data.tofile(stream)
    return paths
