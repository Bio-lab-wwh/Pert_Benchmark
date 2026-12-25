"""Signed, resumable State metadata preparation and large-file fingerprints."""
import hashlib
import json
import os
from pathlib import Path
import time

from run_baseline.artifacts import atomic_json


def save_metadata(path, payload):
    """Atomic, compressed metadata only; never materialize expression/counts."""
    import pandas as pd
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pd.to_pickle(payload, temporary, compression={"method": "gzip", "compresslevel": 1})
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_metadata(path):
    # Read only adapter-owned local cache files inside a verified signed job.
    import pandas as pd
    return pd.read_pickle(path, compression="gzip")


def prepare_workspace(folder, target, signature):
    work = folder / f".{target}.prepare"
    if work.is_symlink() or work.resolve().parent != folder.resolve():
        raise ValueError("Unsafe State preparation cache path")
    manifest = work / "job.json"
    if manifest.is_file():
        if json.loads(manifest.read_text(encoding="utf-8"))["signature"] != signature:
            raise ValueError(f"State preparation identity changed; cache retained at {work}. Use another --output-dir")
    elif work.exists():
        raise ValueError(f"Unrecognized State preparation directory retained: {work}")
    else:
        work.mkdir()
        atomic_json(manifest, {"signature": signature})
    return work


def preparation_signature(provenance):
    """Metadata depends on fixed inputs/reader, not model or worker settings."""
    readers = {name: digest for name, digest in provenance["code_sha256"].items()
               if Path(name).name in {"data.py", "inputs.py", "official.py"} and Path(name).parent.name == "State"}
    if len(readers) != 3:
        raise ValueError("State metadata reader fingerprint missing or ambiguous")
    identity = {"cache_schema": 2, "inputs": provenance["inputs"],
                "fold_manifest_sha256": provenance["fold_manifest_sha256"], "reader": readers}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def cleanup_preparation(folder, target):
    import shutil
    work = folder / f".{target}.prepare"
    if work.is_symlink() or work.resolve().parent != folder.resolve():
        raise ValueError("Unsafe State preparation cleanup path")
    if work.exists():
        shutil.rmtree(work)

class FingerprintCache:
    def __init__(self, path, reuse=True):
        self.path, self.reuse = Path(path), reuse
        self.entries = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}

    @staticmethod
    def stamp(path):
        s = path.stat()
        return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino]

    def digest(self, path):
        path = Path(path).resolve()
        key, before = str(path), self.stamp(path)
        cached = self.entries.get(key)
        if self.reuse and cached and cached["stamp"] == before:
            print(f"[Hash/reuse] {path.name}", flush=True)
            return cached["sha256"]
        print(f"[Hash/read] {path} ({before[0]/1024**3:.2f} GiB)", flush=True)
        digest, count, last = hashlib.sha256(), 0, time.monotonic()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
                count += len(block)
                if time.monotonic() - last >= 30:
                    print(f"[Hash/progress] {path.name}: {count/1024**3:.2f}/{before[0]/1024**3:.2f} GiB", flush=True)
                    last = time.monotonic()
        if self.stamp(path) != before:
            raise RuntimeError(f"Input changed while hashing: {path}")
        value = digest.hexdigest()
        self.entries[key] = {"stamp": before, "sha256": value}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self.path, self.entries)
        return value

