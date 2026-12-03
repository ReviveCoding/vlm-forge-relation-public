"""Run identity, immutable receipts and resumable single-writer case publication."""

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import fcntl
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import unicodedata

from run_state import atomic_json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/g3-study-v1.json"
TASKS = ("max", "min")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with Path(path).open(encoding="utf8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def settings():
    return read(CONFIG)


def jsonl(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalized(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def unique(rows, key):
    indexed = {}
    for r in rows:
        k = key(r)
        require(k not in indexed, f"duplicate key {k}")
        indexed[k] = r
    return indexed


def now():
    return datetime.now(timezone.utc).isoformat()


def commit(root):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def provenance(asset_root, job, output):
    requested = Path(os.environ.get("G3_CODE_ROOT", ROOT)).resolve()
    require(requested == ROOT, "selected code root differs from the invoked checkout")
    paths = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(ROOT),
            "ls-files",
            "-co",
            "--exclude-standard",
            "-z",
            "--",
            "g3",
            "configs",
            "scripts",
        ]
    ).split(b"\0")
    sources = {
        os.fsdecode(n): file_hash(ROOT / os.fsdecode(n)) if (ROOT / os.fsdecode(n)).is_file() else None
        for n in paths
        if n
    }
    asset = Path(asset_root).resolve()
    ocr = os.environ.get("G3_OCR_EXECUTABLE", str(asset / "runtime/ocr/bin/tesseract"))
    from importlib.metadata import version, PackageNotFoundError

    versions = {}
    for name in ("torch", "transformers", "tokenizers", "numpy", "scipy", "pillow", "accelerate"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return dict(
        packages=versions,
        code_root=str(ROOT),
        code_commit=commit(ROOT),
        code_digest=digest(sources),
        asset_root=str(asset),
        config_sha256=file_hash(CONFIG),
        interpreter=sys.executable,
        python=sys.version,
        platform=platform.platform(),
        cpu=platform.machine(),
        ocr=ocr,
        ocr_sha256=file_hash(ocr) if Path(ocr).is_file() else None,
        env={
            k: os.environ.get(k)
            for k in (
                "G3_CPU_PYTHON",
                "G3_GPU_PYTHON",
                "TESSDATA_PREFIX",
                "OMP_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        job_sha256=digest(job),
        seed=job.get("seed", 20261127),
        output=str(output.resolve()),
    )


def pin(path, value):
    if path.exists():
        require(digest(read(path)) == digest(value), f"frozen identity differs: {path.name}")
    else:
        atomic_json(path, value)


class Run:
    """Caller holds one process lock over validation, action and publication."""

    def __init__(self, directory, no_redundant_writes=False):
        self.path = Path(directory)
        self.quiet = no_redundant_writes

    def state(self, value):
        path = self.path / "run_state.json"
        if self.quiet and path.exists() and read(path) == value:
            return
        atomic_json(path, value)

    @contextmanager
    def open(self, identity):
        self.path.mkdir(parents=True, exist_ok=True)
        require(
            (self.path / "protocol.json").exists() or not any(p.name != ".lock" for p in self.path.iterdir()),
            "existing output lacks study identity",
        )
        with (self.path / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pin(self.path / "protocol.json", identity)
            path = self.path / "freeze.json"
            if not path.exists():
                atomic_json(path, dict(protocol_sha256=digest(identity), frozen_at=now()))
            require(read(path)["protocol_sha256"] == digest(identity), "freeze mismatch")
            yield self

    def case(self, key, action):
        self.state(dict(status="running"))
        directory = self.path / "cases"
        directory.mkdir(exist_ok=True)
        path = directory / (digest(key) + ".json")
        if path.exists():
            entry = read(path)
            require(
                digest(entry["key"]) == digest(key) and entry["digest"] == digest(entry["value"]),
                "invalid case receipt",
            )
            return entry["value"]
        journal = self.path / "attempts.jsonl"
        from release_accounting import Journal

        if journal.exists():
            # Preserve a torn terminal append, then atomically restore the parsable prefix.
            with journal.open("rb") as inp:
                if inp.seek(0, 2):
                    inp.seek(-1, 2)
                    torn = inp.read(1) != b"\n"
                else:
                    torn = False
            if torn:
                data = journal.read_bytes()
                prefix, _, tail = data.rpartition(b"\n")
                pin(
                    self.path / ("unknown-" + hashlib.sha256(tail).hexdigest() + ".json"),
                    dict(disposition="unknown", bytes=tail.hex()),
                )
                import tempfile

                with tempfile.NamedTemporaryFile(dir=self.path, delete=False) as f:
                    f.write(prefix + b"\n" if prefix else b"")
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(f.name, journal)
        log = Journal(journal)
        with log.attempt("case", key=key):
            value = action()
            atomic_json(path, dict(key=key, value=value, digest=digest(value)))
        return value

    def publish(self, result):
        pin(self.path / "summary.json", result)
        self.state(dict(status="complete", summary_sha256=digest(result)))


def safe_output(asset, output, name):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name), "invalid run id")
    dest = (Path(output) / name).resolve()
    if dest.is_relative_to(ROOT):
        require(not any(part.startswith(".") for part in dest.relative_to(ROOT).parts), "protected output path")
    protected = [
        ROOT / "runs",
        ROOT / "analysis_20261127",
        ROOT / "results",
        ROOT / ".git",
        ROOT / "scripts",
        ROOT / "configs",
        ROOT / "tests",
        Path(asset).resolve() / "work",
        Path(asset).resolve() / "reference_kit",
    ]
    if Path(asset).resolve() != ROOT:
        protected.append(Path(asset).resolve())
    require(not any(dest.is_relative_to(p.resolve()) for p in protected), "protected output path")
    require(
        not any((p / "protocol.json").exists() or (p / "summary.json").exists() for p in dest.parents),
        "output nested inside an existing study",
    )
    return dest
