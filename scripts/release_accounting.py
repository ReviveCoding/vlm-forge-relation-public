"""Diagnostics for newly staged experiments. Never include image pixels, logits or prompts."""
from contextlib import contextmanager, nullcontext
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import tempfile
import time
import uuid


def training_donors(rows, roles):
    """Keep source indices aligned with the original, unfiltered tile map."""
    if len(roles) != len(rows) or set(roles) != {row["id"] for row in rows}:
        raise ValueError("Source and parent assignment inventories differ")
    for index, row in enumerate(rows):
        if roles[row["id"]] in ("student_train", "retention_train"):
            yield index, row


@contextmanager
def _target_lock(path):
    # Keep a stable lock inode when replacing the data file.
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class Journal:
    def __init__(self, path):
        self.path = path
        self.buffer = None

    def write(self, event, **data):
        row = dict(event=event, **data)
        if self.buffer is None:
            self.append([row])
        else:
            self.buffer.append(row)

    def append(self, rows):
        lock = _target_lock(self.path) if self.path.name == "teacher_targets.jsonl" else nullcontext()
        with lock, self.path.open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            out.flush()
            os.fsync(out.fileno())

    @contextmanager
    def timed_block(self, arm, block):
        # A hard kill leaves a started block with unknown progress. Under normal
        # or exceptional exit, flush step records outside the adaptation timer.
        with self.attempt("training_block", arm=arm, block=block):
            self.buffer = []
            try:
                yield
            finally:
                rows, self.buffer = self.buffer, None
                self.append(rows)

    @contextmanager
    def attempt(self, event, **data):
        key = uuid.uuid4().hex
        self.write(event, status="started", attempt=key, **data)
        start = time.perf_counter()
        try:
            yield key
        except BaseException as exc:
            self.write(event, status="failed", attempt=key, error=type(exc).__name__,
                       seconds=time.perf_counter() - start)
            raise
        else:
            self.write(event, status="completed", attempt=key, seconds=time.perf_counter() - start)


def record_selection(journal, arm, block, originals, chosen, *, rng_seed=None, **inputs):
    selection = [k for i, k in enumerate(originals) if i in chosen]
    if rng_seed is not None:
        probability = [len(selection) / len(originals)] * len(originals)
    else:
        probability = [int(i in chosen) for i in range(len(originals))]
    journal.write("selection", arm=arm, block=block, candidates=originals, selected=selection,
                  inclusion_probability=probability, rng_seed=rng_seed, **inputs)


def _target_responses(originals, sources):
    for source in sources:
        with source.open(encoding="utf-8") as source_file:
            for line in source_file:
                row = json.loads(line)
                if row["query_id"].endswith("_repeat"):
                    disposition = "repeat_check"
                elif row["code"] == 0 and row["image_id"] in originals:
                    disposition = "training_target"
                else:
                    disposition = "unused_for_training"
                yield dict(event="response", query=row["query_id"], original=row["image_id"],
                           collection=source.parent.name, disposition=disposition)


def record_targets(journal, originals, sources):
    """Rebuild derived responses after the kit validates the training-target join."""
    path = journal.path
    with _target_lock(path):
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             delete=False) as output:
                tmp = Path(output.name)
                if path.exists():
                    with path.open(encoding="utf-8") as previous:
                        for line in previous:
                            if not line.endswith("\n"):
                                raise ValueError("Incomplete target journal entry")
                            if json.loads(line)["event"] != "response":
                                output.write(line)
                for row in _target_responses(originals, sources):
                    output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(tmp, path)
            if os.name == "posix":
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def record_ocr_error(error, crop_sha, reader, angle):
    Journal(Path(os.environ["G3_OCR_EVENTS"])).write(
        "ocr_failure", error=type(error).__name__, crop_sha256=crop_sha, reader=reader, angle=angle)


def summarize_journal(path):
    """Aggregate one collector or student ledger. Query IDs are local to that collector."""
    attempts = {}
    planned, completed, started = set(), set(), set()
    query_attempts = repeats = forwards = cache_uses = 0
    planned_updates = None
    dispositions = Counter()
    seconds = Counter()
    incomplete_tail = False
    with path.open() as lines:
        for line in lines:
            if not line.endswith("\n"):
                incomplete_tail = True
                break
            row = json.loads(line)
            event = row["event"]
            if event == "inventory":
                planned.update(row.get("queries", []))
                completed.update(row.get("already_recorded", []))
                planned_updates = row.get("planned_updates", planned_updates)
            elif row.get("status") == "started":
                queries = row.get("queries", [])
                attempts[row["attempt"]] = (event, "unfinished", queries)
                if event == "teacher_batch":
                    started.update(queries)
                    query_attempts += len(queries)
                    repeats += sum(row["validation"])
            elif row.get("status") in ("completed", "failed"):
                kind, status, queries = attempts[row["attempt"]]
                if kind != event or status != "unfinished":
                    raise ValueError("Inconsistent attempt ledger")
                attempts[row["attempt"]] = (event, row["status"], queries)
                seconds[event] += row["seconds"]
                if event == "teacher_batch" and row["status"] == "completed":
                    completed.update(queries)
            elif event == "teacher_forward_started":
                forwards += 1
            elif event == "teacher_cache_used":
                cache_uses += 1
            elif event == "response":
                dispositions[row["disposition"]] += 1
    # A batch can be interrupted after some of its response rows reach disk.
    results = path.parent / "teacher_logits.jsonl"
    if planned and results.is_file():
        with results.open() as lines:
            for line in lines:
                if line.endswith("\n"):
                    completed.add(json.loads(line)["query_id"])
                else:
                    incomplete_tail = True
    counts = defaultdict(Counter)
    for event, status, _ in attempts.values():
        counts[event][status] += 1
    return dict(attempts=dict(counts), seconds_by_event=dict(seconds),
                teacher_queries=dict(planned=len(planned), completed_unique=len(planned & completed),
                                    outstanding=len(planned - completed), never_attempted=len(planned - started - completed)),
                query_attempts=query_attempts, repeat_query_attempts=repeats, forward_attempts=forwards,
                planned_student_updates=planned_updates, cache_uses=cache_uses,
                response_dispositions=dict(dispositions), incomplete_tail=incomplete_tail)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Summarize new G3 cost journals by collector and fit stage.")
    parser.add_argument("run", type=Path)
    directory = parser.parse_args().run
    journals = sorted(p for name in ("teacher_attempts.jsonl", "teacher_targets.jsonl", "student_events.jsonl")
                      for p in directory.rglob(name))
    if not journals:
        parser.error("This run has no cost journals")
    print(json.dumps({str(p.relative_to(directory)): summarize_journal(p) for p in journals}, indent=2))
