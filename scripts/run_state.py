"""Diagnostic accounting for active pilots; never a scientific score summary."""
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile


def atomic_json(path, value):
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            f.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class RunState:
    def __init__(self, path, keys):
        self.path = path
        self.cases = {key: {"id": key, "state": "pending"} for key in keys}
        self.status = "incomplete"
        self.error = None
        self.save()

    def save(self):
        counts = Counter(row["state"] for row in self.cases.values())
        atomic_json(self.path, {
            "kind": "pilot_diagnostics_v1", "status": self.status,
            "expected": {"charts": len(self.cases), "questions": 2 * len(self.cases)},
            "counts": {state: {"charts": counts[state], "questions": 2 * counts[state]}
                       for state in ("completed", "failed", "deferred", "pending")},
            "question_tasks": ["max", "min"],
            "cases": list(self.cases.values()), "run_error": self.error,
        })

    @contextmanager
    def case(self, key):
        try:
            yield
        except Exception as error:
            self.cases[key].update(state="failed", error_type=type(error).__name__)
            self.save()
            raise
        else:
            self.cases[key]["state"] = "completed"
            self.save()

    def defer_pending(self, reason):
        for row in self.cases.values():
            if row["state"] == "pending":
                row.update(state="deferred", reason=reason)
        self.save()

    @contextmanager
    def running(self):
        try:
            yield
        except BaseException as error:
            # Interruptions without a completed checkpoint remain pending, not failed.
            self.error = type(error).__name__
            self.save()
            raise

    def finish(self):
        if any(row["state"] != "completed" for row in self.cases.values()):
            raise ValueError("Cannot complete a run with unfinished cases")
        self.status = "complete"
        self.save()
