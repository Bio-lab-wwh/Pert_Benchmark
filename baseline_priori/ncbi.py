"""Download the benchmark's NCBI token subset, without downloading the 43 GB file.

Run this file in the remote IDE. Defaults cover Norman, six unseen-perturbation
datasets and all four cell-line folds. Only H5AD metadata is read, never X/counts.
The output is an ordinary official PIE source directory. Rerunning resumes the
download after verifying previously committed blocks. --plan-only prints space
requirements without downloading token vectors.

ncbi_config.json controls endpoints/proxy without IDE command-line arguments.
Before networking, Linux exports ncbi_request.json. Copy this request and the
script/config to the same project on a networked Windows computer and run this
file there; no H5AD/anndata/PyTorch are needed in that mode, only NumPy. Copy the
completed ncbi_text directory back to the server.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
REVISION = "fb624a5158a7f37dfa13a015cdacadb985549d26"
REMOTE = "https://huggingface.co/datasets/arcinstitute/PIE_sources/resolve/" + REVISION + "/ncbi_text/"
FILES = {"double_pert": ("norman",),
         "unseen_pert": ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko"),
         "unseen_cell": ("replogle_k562", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat")}
DEFAULT_NETWORK = {"endpoints": ["https://hf-mirror.com", "https://huggingface.co"],
                   "proxy": None, "timeout": 20, "retries": 3,
                   "workers": 4, "chunk_mib": 8, "request_file": None}
REQUEST_FILE = Path(__file__).resolve().with_name("ncbi_request.json")


def ensure_environment():
    sys.path.insert(0, str(ROOT))
    prefix = (ROOT / "run_baseline/PIE/env312").resolve()
    if os.name == "nt" and not (prefix / "python.exe").is_file() and not (prefix / "Scripts/python.exe").is_file():
        if sys.version_info < (3, 9):
            raise SystemExit("Local NCBI download needs Python >=3.9 with NumPy")
        print(f"[NCBI environment] Local Windows downloader: {sys.executable}", flush=True)
        return
    from run_baseline.PIE.bootstrap import environment_python, child_environment
    if Path(sys.prefix).resolve() == prefix:
        if not ((3, 12) <= sys.version_info[:2] < (3, 14)):
            raise SystemExit("PIE/env312 must use Python 3.12 or 3.13")
        return
    if os.environ.get("PERT_BENCHMARK_NCBI_REEXEC") == str(prefix):
        raise SystemExit("NCBI interpreter prefix is still wrong; check PIE/env312")
    python = environment_python(prefix)
    env = child_environment(prefix, sys.prefix, os.environ)
    env["PERT_BENCHMARK_NCBI_REEXEC"] = str(prefix)
    print(f"[NCBI environment] Switching to {python}", flush=True)
    os.execve(str(python), [str(python), "-u", str(Path(__file__).resolve()), *sys.argv[1:]], env)


if __name__ == "__main__":
    ensure_environment()  # Must precede NumPy/anndata imports in the old IDE interpreter.

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("NCBI downloader requires NumPy; choose a local Python interpreter that has NumPy installed") from exc


def digest(value):
    return hashlib.sha256(value).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()


def atomic_json(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def download_lock(stage):
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / "download.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.write(b"\0")
                stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another NCBI downloader is running; do not launch a second copy") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def endpoint_base(endpoint):
    parsed = urllib.parse.urlsplit(endpoint.strip().rstrip("/"))
    if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.fragment or parsed.username:
        raise ValueError("Download endpoints must be HTTPS origin/prefix URLs, without credentials or query strings")
    return urllib.parse.urlunsplit(parsed) + "/datasets/arcinstitute/PIE_sources/resolve/" + REVISION + "/ncbi_text/"


def connection_reason(exc):
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    code = getattr(reason, "errno", None)
    if code in (101, 113, 10051, 10065):
        return "network/host unreachable"
    if code is not None:
        return f"socket error {code}"
    if isinstance(reason, TimeoutError):
        return "connection timed out"
    return type(reason).__name__  # Do not print signed URLs or proxy credentials.


class RangeProtocolError(ValueError):
    pass


class RemoteSource:
    def __init__(self, base=REMOTE, retries=3, timeout=20, endpoints=None, proxy=None):
        # Scientific/recovery identity always uses the pinned official URL.
        # Changing mirrors/proxy must not invalidate verified payload blocks.
        self.base, self.retries, self.timeout = base, retries, timeout
        self.bases = list(dict.fromkeys(endpoint_base(value) for value in endpoints)) if endpoints else [base]
        self.used_bases, self._preferred, self._lock = set(), self.bases[0], threading.Lock()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy})) if proxy else None

    def _read(self, request, start, stop, total, limit):
        open_url = self.opener.open if self.opener else urllib.request.urlopen
        with open_url(request, timeout=self.timeout) as response:
            ranged = start is not None
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise RangeProtocolError("Compressed response cannot be used for byte ranges")
            if ranged:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status != 206 or match is None:
                    raise RangeProtocolError("Server ignored Range; refused full-file response before reading payload")
                left, right, actual_total = map(int, match.groups())
                if (left, right) != (start, stop) or (total is not None and actual_total != total):
                    raise RangeProtocolError("Server returned a different range/file size")
                expected = stop - start + 1
            else:
                if response.status != 200:
                    raise RangeProtocolError("Unexpected metadata HTTP status")
                actual_total, expected = None, limit
            body = response.read(expected + 1)
            if (ranged and len(body) != expected) or (not ranged and len(body) > limit):
                raise OSError("HTTP body length disagrees with requested range/metadata limit")
            return body, actual_total

    def fetch(self, name, start=None, stop=None, total=None, limit=2_000_000):
        """Validate Range BEFORE reading a body; never fall back to a full download."""
        ranged = start is not None
        last_error = None
        for attempt in range(self.retries):
            # Include the interval in the URL: avoid a CDN/proxy serving another
            # interval's cached response. Follow fresh HF redirects on each retry.
            params = {"download": "true"}
            if ranged:
                params["ncbi_range"] = f"{start}-{stop}"
            if attempt:
                params["ncbi_retry"] = str(time.time_ns())
            with self._lock:
                bases = [self._preferred] + [value for value in self.bases if value != self._preferred]
            permanent = []
            for base in bases:
                request = urllib.request.Request(base + name + "?" + urllib.parse.urlencode(params),
                                                 headers={"Accept-Encoding": "identity", "User-Agent": "Pert-Benchmark-NCBI-subset"})
                if ranged:
                    request.add_header("Range", f"bytes={start}-{stop}")
                try:
                    result = self._read(request, start, stop, total, limit)
                    with self._lock:
                        changed = self._preferred != base
                        self._preferred = base
                        self.used_bases.add(base)
                    if changed:
                        print(f"[NCBI/endpoint] switched to {urllib.parse.urlsplit(base).netloc}", flush=True)
                    return result
                except (OSError, urllib.error.URLError, http.client.HTTPException, RangeProtocolError) as exc:
                    last_error = exc
                    reason = str(exc) if isinstance(exc, RangeProtocolError) else connection_reason(exc)
                    permanent.append(isinstance(exc, RangeProtocolError) or reason == "network/host unreachable")
                    print(f"[NCBI/connect] {urllib.parse.urlsplit(base).netloc}/{name}: {reason}", flush=True)
            # Repeating a missing route or unsupported Range cannot repair it.
            if all(permanent):
                break
            if attempt + 1 < self.retries:
                print(f"[NCBI/retry] {name}: attempt {attempt+2}/{self.retries}", flush=True)
                time.sleep(min(2 ** attempt, 15))
        raise RuntimeError(
            f"Cannot download {name} from any configured endpoint. Progress retained. "
            "Check ncbi_config.json endpoints/proxy or the server's outbound network. "
            f"If this server has no Internet, copy {REQUEST_FILE.name} to a networked computer and run ncbi.py there; "
            "then copy the completed PIE_sources/ncbi_text directory back."
        ) from last_error


def collect_genes(division_root, h5ads=None, gene_list=None):
    """Panel union PLUS all perturbation members: an input prior indexes perts."""
    genes, records = set(), []
    files = h5ads if h5ads else ([] if gene_list else [division_root / task / (key + ".h5ad")
                                                     for task, keys in FILES.items() for key in keys])
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Prepared benchmark files missing (no partial benchmark is silently assumed):\n" + "\n".join(missing))
    if files:
        import h5py
        try:
            from anndata.io import read_elem
        except ImportError:
            from anndata.experimental import read_elem
        for path in files:
            with h5py.File(path, "r") as handle:
                # var is the prepared panel (or union of all four fold panels).
                var = read_elem(handle["var"])
                panel = sorted(set(map(str, var.index)))
                column = read_elem(handle["obs/condition"])
                distinct = column.unique() if hasattr(column, "unique") else np.unique(column)
                conditions = sorted(set(map(str, distinct)))
            targets = {gene for condition in conditions for gene in condition.split("+") if gene and gene != "ctrl"}
            genes.update(panel)
            genes.update(targets)
            records.append({"file": str(path.resolve()), "n_panel_genes": len(panel),
                            "n_target_genes": len(targets),
                            "panel_sha256": digest(json_bytes(panel)), "conditions_sha256": digest(json_bytes(conditions))})
            print(f"[NCBI/metadata] {path.name}: panel={len(panel)}, perturbation genes={len(targets)}; X not read", flush=True)
    if gene_list:
        content = gene_list.read_text(encoding="utf-8-sig")
        genes.update(line.strip() for line in content.splitlines() if line.strip() and not line.lstrip().startswith("#"))
        records.append({"gene_list": str(gene_list.resolve()), "sha256": digest(content.encode())})
    genes.discard("ctrl")
    if not genes:
        raise ValueError("No requested panel/perturbation genes")
    return sorted(genes), records


def source_mapping(keys, normalize):
    candidates = {}
    for key in keys:
        candidates.setdefault(normalize(key), set()).add(key)
    return {canonical: canonical if canonical in originals else next(iter(originals))
            for canonical, originals in candidates.items() if canonical in originals or len(originals) == 1}


class PortableNormalizer:
    """Same symbol resolution as GeneNormalizer, with the server's exported map."""
    def __init__(self, lookup):
        self.lookup = lookup

    def resolve(self, name):
        value = str(name).strip().strip('"').strip("'")
        if re.fullmatch(r"ENSG\d+\.\d+", value):
            value = value.split(".")[0]
        return self.lookup.get(value, value)


def export_request(path, requested, inputs, normalizer, annotation_sha):
    payload = {"schema": 1, "official_revision": REVISION, "requested_genes": requested,
               "inputs": inputs, "normalization_map": normalizer.lookup,
               "annotation_sha256": annotation_sha}
    atomic_json(path, {**payload, "request_sha256": digest(json_bytes(payload))})
    print(f"[NCBI/request] saved portable gene request: {path}", flush=True)


def load_request(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.pop("request_sha256", None)
    if digest(json_bytes(payload)) != expected:
        raise ValueError("Portable NCBI request checksum mismatch; copy it again from the server")
    if payload.get("schema") != 1 or payload.get("official_revision") != REVISION:
        raise ValueError("Unsupported portable request/revision")
    requested, lookup = payload["requested_genes"], payload["normalization_map"]
    if not isinstance(requested, list) or not requested or not all(isinstance(x, str) for x in requested):
        raise ValueError("Invalid requested gene list")
    if not isinstance(lookup, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in lookup.items()):
        raise ValueError("Invalid exported HGNC normalization map")
    print(f"[NCBI/request] loading {len(requested)} server genes from {path}; no H5AD required", flush=True)
    return requested, payload["inputs"], PortableNormalizer(lookup), payload["annotation_sha256"]


def flat_aliases(raw):
    """The pinned source ships a flat bare-symbol YAML map, not nested YAML.

    Parsing this narrow format avoids a PyYAML dependency for Windows downloads.
    Unexpected syntax is rejected instead of silently changing alias semantics.
    """
    result = {}
    for line in raw.decode("utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line == "{}":
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*:\s*([A-Za-z0-9_.-]+)\s*(?:#.*)?", line)
        if match is None:
            raise ValueError("Unexpected pinned aliases.yaml syntax")
        key, value = match.groups()
        if key in result:
            raise ValueError("Duplicate official alias key")
        result[key] = value
    return result


def make_plan(meta, offsets, requested, normalize, aliases, header, chunk_bytes):
    if (meta["name"], meta["layout"], meta["index"], meta["dim"], meta["dtype"]) != ("ncbi_text", "token", "pert", 2048, "float16"):
        raise ValueError("Unexpected official ncbi_text format")
    keys = meta["keys"]
    if len(keys) != len(set(keys)) or offsets.dtype != np.int64 or offsets.shape != (len(keys)+1,):
        raise ValueError("Invalid official keys/offsets")
    if offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError("Invalid official token offsets")
    mapping, selected, missing, matches = source_mapping(keys, normalize), set(), [], {}
    for raw in requested:
        canonical = normalize(raw)
        # Matches BenchmarkLookup followed by the official source's alias table.
        key = mapping.get(canonical)
        if key is None:
            key = aliases.get(canonical, canonical)
        if key in keys:
            selected.add(key)
            matches[raw] = key
        else:
            missing.append(raw)
    # Keep an ambiguous normalized key ambiguous after subsetting. Otherwise
    # removing one of its candidates could change BenchmarkLookup's resolution.
    wanted = {normalize(raw) for raw in requested}
    selected.update(key for key in keys if normalize(key) in wanted and normalize(key) not in mapping)
    if not selected:
        raise ValueError("None of the requested genes has an official ncbi_text entry")
    chosen = [i for i, key in enumerate(keys) if key in selected]
    lengths = np.asarray([int(offsets[i+1])-int(offsets[i]) for i in chosen], dtype=np.int64)
    local_offsets = np.r_[np.int64(0), lengths.cumsum()]
    row_bytes = meta["dim"] * np.dtype(meta["dtype"]).itemsize
    chunk_bytes = max(row_bytes, chunk_bytes // row_bytes * row_bytes)
    # Merge only genuinely adjacent selected genes; never fetch omitted genes.
    spans = []
    for j, i in enumerate(chosen):
        start = header + int(offsets[i]) * row_bytes
        stop = header + int(offsets[i+1]) * row_bytes
        destination = int(local_offsets[j]) * row_bytes
        if spans and spans[-1][1] == start:
            spans[-1][1] = stop
        else:
            spans.append([start, stop, destination])
    chunks = []
    for start, stop, destination in spans:
        for left in range(start, stop, chunk_bytes):
            right = min(left + chunk_bytes, stop)
            chunks.append([left, right, destination + left - start])
    return {"keys": [keys[i] for i in chosen], "offsets": local_offsets.tolist(),
            "matches": matches, "missing_genes": missing, "n_requested": len(requested),
            "n_available_official": len(keys), "n_tokens": int(local_offsets[-1]),
            "payload_bytes": int(local_offsets[-1])*row_bytes, "chunks": chunks}


def npy_header(raw):
    stream = io.BytesIO(raw)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("Unsupported official NPY header version")
    return shape, fortran, dtype, stream.tell()


def prepare_plan(remote, requested, normalize, inputs, annotation_sha, chunk_bytes):
    meta_raw, _ = remote.fetch("meta.json")
    offsets_raw, _ = remote.fetch("offsets.npy", limit=1_000_000)
    aliases_raw, _ = remote.fetch("aliases.yaml", limit=100_000)
    meta = json.loads(meta_raw)
    offsets = np.load(io.BytesIO(offsets_raw), allow_pickle=False)
    aliases = flat_aliases(aliases_raw)
    raw, total = remote.fetch("embeddings.npy", 0, 255)
    shape, fortran, dtype, header = npy_header(raw)
    if shape != (int(offsets[-1]), meta["dim"]) or fortran or dtype != np.dtype(meta["dtype"]):
        raise ValueError("Official embeddings header disagrees with metadata/offsets")
    if header + int(np.prod(shape))*dtype.itemsize != total:
        raise ValueError("Official embeddings file size disagrees with NPY header")
    plan = make_plan(meta, offsets, requested, normalize, aliases, header, chunk_bytes)
    identity = {"schema": 1, "revision": REVISION, "base_url": remote.base,
                "meta_sha256": digest(meta_raw), "offsets_sha256": digest(offsets_raw),
                "aliases_sha256": digest(aliases_raw), "remote_bytes": total,
                "requested_sha256": digest(json_bytes(requested)), "annotation_sha256": annotation_sha,
                "plan_sha256": digest(json_bytes(plan)), "inputs": inputs}
    return meta, aliases_raw, plan, identity


def transfer(remote, source, stage, plan, identity, workers):
    """One compact source, one sequential journal; at most workers blocks in RAM."""
    state_file = stage / "progress.json"
    output = source / "embeddings.npy"
    source.mkdir(exist_ok=True)
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state["identity"] != identity:
            raise ValueError(f"Download inputs/plan changed. Existing progress retained at {stage}; use --output with a new directory")
        checksums = state["chunk_sha256"]
        if len(checksums) > len(plan["chunks"]):
            raise ValueError("Invalid download recovery journal")
    else:
        checksums = []
        if output.exists():
            raise ValueError(f"Unrecognized staging array without a journal, retained: {output}")
        # Record ownership before allocation: interruption during NPY header
        # creation is recoverable when no payload block has been committed.
        atomic_json(state_file, {"identity": identity, "chunk_sha256": []})
    try:
        array = np.load(output, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError):
        if checksums:
            raise ValueError("Committed recovery array is unreadable; retained unchanged")
        array = np.lib.format.open_memmap(output, mode="w+", dtype=np.float16,
                                         shape=(plan["n_tokens"], 2048))
        array.flush()
    if array.shape != (plan["n_tokens"], 2048) or array.dtype != np.float16:
        raise ValueError("Recovery array shape/dtype disagrees with plan")
    local_header = array.offset
    del array
    # Verify all committed blocks locally. On corruption, resume at that block;
    # never accept a partly written chunk based only on file size.
    with output.open("r+b") as stream:
        good = 0
        for i, checksum in enumerate(checksums):
            left, right, destination = plan["chunks"][i]
            stream.seek(local_header + destination)
            if digest(stream.read(right-left)) != checksum:
                print(f"[NCBI/recovery] block {i} failed checksum; refetching from this block", flush=True)
                break
            good += 1
        checksums = checksums[:good]

        def commit():
            stream.flush()
            os.fsync(stream.fileno())
            atomic_json(state_file, {"identity": identity, "chunk_sha256": checksums})

        commit()
        done_bytes = sum(right-left for left, right, _ in plan["chunks"][:good])
        print(f"[NCBI/resume] verified {good}/{len(plan['chunks'])} blocks; {done_bytes/1024**3:.3f} GiB", flush=True)
        # Check remaining physical space (st_size can include sparse holes).
        allocated = getattr(output.stat(), "st_blocks", 0) * 512
        # On Linux count allocated blocks, not the sparse file's logical length.
        # A corrupted checkpoint may need refetching without needing new space.
        additional = max(0, plan["payload_bytes"] + local_header - max(allocated, done_bytes))
        if shutil.disk_usage(stage).free < additional + 32*1024**2:
            raise OSError(f"Insufficient free disk: need approximately {additional/1024**3:.2f} GiB more; progress retained")
        started, initial = time.monotonic(), done_bytes

        def fetch(chunk):
            left, right, _ = chunk
            raw, _ = remote.fetch("embeddings.npy", left, right-1, identity["remote_bytes"])
            if len(raw) != right-left or not np.isfinite(np.frombuffer(raw, dtype=np.float16)).all():
                raise ValueError("Invalid/nonfinite official token block")
            return raw

        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Batch submission bounds completed-but-not-yet-committed payloads.
            for first in range(good, len(plan["chunks"]), workers):
                batch = plan["chunks"][first:first+workers]
                futures = [executor.submit(fetch, chunk) for chunk in batch]
                for chunk, future in zip(batch, futures):
                    raw = future.result()
                    stream.seek(local_header + chunk[2])
                    stream.write(raw)
                    checksums.append(digest(raw))
                    commit()
                    done_bytes += len(raw)
                elapsed = max(time.monotonic()-started, .001)
                rate = (done_bytes-initial)/elapsed
                eta = (plan["payload_bytes"]-done_bytes)/rate/60 if rate else 0
                print(f"[NCBI/download] {len(checksums)}/{len(plan['chunks'])} blocks; "
                      f"{done_bytes/1024**3:.3f}/{plan['payload_bytes']/1024**3:.3f} GiB; "
                      f"{rate/1024**2:.2f} MiB/s; ETA {eta:.1f} min", flush=True)
    return checksums


def publish(output, stage, meta, aliases_raw, plan, identity, checksums, transport_endpoints=None):
    source = stage / "source"
    np.save(source / "offsets.npy", np.asarray(plan["offsets"], dtype=np.int64), allow_pickle=False)
    (source / "aliases.yaml").write_bytes(aliases_raw)
    subset = {"method": "HTTP byte ranges; all tokens retained byte-for-byte; no re-embedding",
              "official_revision": REVISION, "n_requested_genes": plan["n_requested"],
              "n_selected_keys": len(plan["keys"]), "n_missing_genes": len(plan["missing_genes"])}
    local_meta = dict(meta, keys=plan["keys"], provenance={**meta["provenance"], "benchmark_subset": subset})
    report = {"status": "complete", "identity": identity, **subset,
              "transport_endpoints": transport_endpoints or [REMOTE],
              "requested_to_official_key": plan["matches"], "missing_genes": plan["missing_genes"],
              "n_tokens": plan["n_tokens"], "payload_bytes": plan["payload_bytes"],
              "chunks": plan["chunks"], "chunk_sha256": checksums,
              "integrity_note": "Pinned HTTPS source and exact Content-Range/size checks; local block SHA256 supports recovery. The full remote file SHA256 is not verified by partial downloading."}
    atomic_json(source / "download_report.json", report)
    atomic_json(source / "meta.json", local_meta)
    # The runtime never sees a half-finished source. No existing source is deleted.
    if output.exists():
        raise FileExistsError(f"Output appeared during download; refusing to replace {output}")
    os.replace(source, output)
    # Keep a tiny audit report in the final source, discard only the owned journal.
    (stage / "progress.json").unlink(missing_ok=True)
    print(f"[NCBI/complete] {output}: {len(plan['keys'])} keys, {plan['payload_bytes']/1024**3:.3f} GiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("ncbi_config.json"))
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output", type=Path, default=ROOT / "baseline_priori/PIE_sources/ncbi_text")
    parser.add_argument("--gene-annotation", type=Path, default=ROOT / "baseline_priori/gene_annotations/hgnc_complete_set.txt")
    parser.add_argument("--h5ad", type=Path, nargs="+", help="Explicit prepared H5AD subset instead of all eleven files")
    parser.add_argument("--gene-list", type=Path, help="Optional one-symbol-per-line list; used alone when --h5ad is omitted")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--chunk-mib", type=int)
    parser.add_argument("--endpoint", nargs="+", help="HTTPS origins; overrides configured endpoints")
    parser.add_argument("--proxy", help="HTTP/HTTPS proxy URL accessible from this computer")
    parser.add_argument("--request", type=Path, help="Portable ncbi_request.json exported on the server")
    parser.add_argument("--export-only", action="store_true", help="Export the portable request without networking")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    config = dict(DEFAULT_NETWORK)
    if args.config.is_file():
        config.update(json.loads(args.config.read_text(encoding="utf-8")))
    for key in ("workers", "chunk_mib"):
        if getattr(args, key) is None:
            setattr(args, key, config[key])
    if type(args.workers) is not int or type(args.chunk_mib) is not int or not 1 <= args.workers <= 16 or not 1 <= args.chunk_mib <= 64:
        parser.error("workers must be 1..16 and chunk-mib 1..64")
    if type(config["retries"]) is not int or not 1 <= config["retries"] <= 10 or type(config["timeout"]) not in (int, float) or not 1 <= config["timeout"] <= 60:
        parser.error("retries must be 1..10 and timeout 1..60 seconds")
    sys.path.insert(0, str(ROOT))
    request = args.request
    if request is None and config["request_file"]:
        request = Path(config["request_file"])
        if not request.is_absolute():
            request = args.config.parent / request
    if request is None and os.name == "nt" and REQUEST_FILE.is_file() and not args.h5ad and not args.gene_list:
        files = [args.division_root / task / (key + ".h5ad") for task, keys in FILES.items() for key in keys]
        if not any(path.exists() for path in files):
            request = REQUEST_FILE
    if request is not None:
        requested, inputs, normalizer, annotation_sha = load_request(request)
    else:
        from divide._common import GeneNormalizer
        requested, inputs = collect_genes(args.division_root, args.h5ad, args.gene_list)
        normalizer = GeneNormalizer(args.gene_annotation)
        annotation_sha = digest(args.gene_annotation.read_bytes())
        # Persist before the first HTTP request, even when the server is offline.
        export_request(REQUEST_FILE, requested, inputs, normalizer, annotation_sha)
    if args.export_only:
        return
    endpoints = args.endpoint if args.endpoint else config["endpoints"]
    if not args.endpoint and os.environ.get("HF_ENDPOINT"):
        endpoints = [os.environ["HF_ENDPOINT"], *endpoints]
    if not isinstance(endpoints, list) or not endpoints or not all(isinstance(value, str) for value in endpoints):
        parser.error("endpoints must be a nonempty list of HTTPS URLs")
    proxy = args.proxy or config["proxy"]
    if proxy:
        parsed = urllib.parse.urlsplit(proxy)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            parser.error("proxy must be an HTTP/HTTPS URL, or null to inherit system proxy settings")
    output = args.output.resolve()
    stage = output.with_name("." + output.name + ".download")
    with download_lock(stage):
        remote = RemoteSource(retries=config["retries"], timeout=config["timeout"], endpoints=endpoints, proxy=proxy)
        print("[NCBI/endpoints] " + " -> ".join(urllib.parse.urlsplit(base).netloc for base in remote.bases), flush=True)
        meta, aliases_raw, plan, identity = prepare_plan(remote, requested, normalizer.resolve, inputs,
                                                        annotation_sha, args.chunk_mib*1024**2)
        print(f"[NCBI/plan] {len(requested)} panel/perturbation genes -> {len(plan['keys'])} official keys; "
              f"{len(plan['missing_genes'])} unavailable; {plan['payload_bytes']/1024**3:.3f} GiB "
              f"instead of {identity['remote_bytes']/1024**3:.3f} GiB", flush=True)
        if plan["missing_genes"]:
            print(f"[NCBI/missing] Not present in the official source (no fabricated vectors): {plan['missing_genes'][:30]}", flush=True)
        if args.plan_only:
            return
        if output.exists():
            report_path = output / "download_report.json"
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            if report.get("status") != "complete" or report.get("identity") != identity:
                raise ValueError(f"Existing source has a different/unknown download identity; retained unchanged: {output}")
            # Never repair/mutate a published source while PIE may be using it.
            print("[NCBI/verify] existing completed source; checking every saved block", flush=True)
            verify_complete(output, plan, report, meta, aliases_raw)
            (stage / "progress.json").unlink(missing_ok=True)
            print("[NCBI/complete] existing source verified; nothing downloaded", flush=True)
            return
        checksums = transfer(remote, stage / "source", stage, plan, identity, args.workers)
        publish(output, stage, meta, aliases_raw, plan, identity, checksums, sorted(remote.used_bases))


def verify_complete(output, plan, report, official_meta=None, aliases_raw=None):
    array = np.load(output / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if array.shape != (plan["n_tokens"], 2048) or array.dtype != np.float16:
        raise ValueError("Completed source embeddings shape/dtype mismatch")
    header = array.offset
    del array
    if len(report["chunk_sha256"]) != len(plan["chunks"]):
        raise ValueError("Completed source has an incomplete checksum ledger")
    if not np.array_equal(np.load(output / "offsets.npy", allow_pickle=False), plan["offsets"]):
        raise ValueError("Completed source offsets changed")
    local_meta = json.loads((output / "meta.json").read_text())
    if local_meta["keys"] != plan["keys"]:
        raise ValueError("Completed source keys changed")
    if official_meta is not None and any(local_meta[k] != official_meta[k]
                                         for k in ("format_version", "name", "layout", "index", "dim", "dtype")):
        raise ValueError("Completed source format metadata changed")
    if aliases_raw is not None and (output / "aliases.yaml").read_bytes() != aliases_raw:
        raise ValueError("Completed source aliases changed")
    with (output / "embeddings.npy").open("rb") as stream:
        for chunk, checksum in zip(plan["chunks"], report["chunk_sha256"]):
            stream.seek(header + chunk[2])
            if digest(stream.read(chunk[1]-chunk[0])) != checksum:
                raise ValueError("Completed source is corrupt; retained unchanged. Use a new --output directory to refetch")


if __name__ == "__main__":
    main()
