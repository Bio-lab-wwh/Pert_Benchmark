"""Restartable file fingerprints and a narrowly verified preparation migration."""
import hashlib
import json
from pathlib import Path
import time

from run_baseline.artifacts import atomic_json


# The immediately preceding adapter revision. Migration reconstructs its entire
# signature with CURRENT input/source hashes; it never trusts a shape match alone.
LEGACY_CODE = {
    "backend.py": "523b65e7a87c65081eebe98432bb7475454da7aa260dcdc3b12fece1ad3141af",
    "bootstrap.py": "8cf59e42ea0243fa6675571457700b9c63c79d54789b0d527faefb71129d11bc",
    "data.py": "6c5143ef814a3b134a050ea604a2f1180ace8b6e19c345c278cf1441fb61d1cc",
    "Double_pert.py": "c7da1699e78d68638b8e32efb7ae95573f4ad185f67bdc723462720d947d09f8",
    "runner.py": "ed87ed8110376b6cd905e655acf9377f1d3a17520087a1406703426298552b29",
    "Unseen_cell.py": "773774728c902aadf76dc062349373ba5c861ab533cbf643fa4dc2889621639d",
    "Unseen_pert.py": "aaaf871589646f194e62b533137a76f0f293587983b6a36597badba1fa45da97",
}
PERFORMANCE_KEYS = {"prepare_workers", "prepare_checkpoint_rows", "prepare_control_cache_mb",
                    "detach_on_disconnect", "reuse_file_hashes"}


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


def legacy_signature(provenance, here, root):
    legacy = dict(provenance)
    legacy["config"] = {k: v for k, v in provenance["config"].items() if k not in PERFORMANCE_KEYS}
    prefix = str(here.relative_to(root))
    legacy["code_sha256"] = {k: v for k, v in provenance["code_sha256"].items()
                             if Path(k).parent != Path(prefix)}
    legacy["code_sha256"].update({str((here / name).relative_to(root)): value for name, value in LEGACY_CODE.items()})
    return hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
