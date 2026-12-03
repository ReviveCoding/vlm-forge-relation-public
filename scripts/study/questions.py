"""Resolve a registered task item from a local, content-pinned wording bank."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

from .core import ROOT, read, require


@lru_cache(maxsize=1)
def _pins():
    return read(ROOT / "configs/question-digests.json")


@lru_cache(maxsize=1)
def _registered_items(path):
    values = read(Path(path))
    for name, digest in _pins().items():
        text = values.get(name)
        require(isinstance(text, str), "registered question missing: " + name)
        require(hashlib.sha256(text.encode()).hexdigest() == digest, "question fingerprint mismatch: " + name)
    return values


def resolve(value):
    if not value.startswith("g3q:"):
        return value
    require(value in _pins(), "unknown question reference: " + value)
    path = os.environ.get("G3_QUESTION_BANK") or ROOT / "configs/registered-questions.json"
    return _registered_items(path)[value]
