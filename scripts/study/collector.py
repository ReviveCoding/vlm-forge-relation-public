"""Restartable 4B collection using staged release drivers and their native query caches."""

from pathlib import Path
import os
import sys
import shutil
import tempfile
from .core import Run, file_hash, digest, require, pin


def recover_tail(path):
    if not path.is_file() or not path.stat().st_size:
        return
    with path.open("rb") as stream:
        stream.seek(-1, 2)
        if stream.read() == b"\n":
            return
    payload = path.read_bytes()
    prefix, sep, tail = payload.rpartition(b"\n")
    # Never assign a success or a zero cost to the interrupted physical attempt.
    pin(
        path.parent / (path.name + "." + digest(tail.hex()) + ".unknown.json"),
        dict(bytes=tail.hex(), status="unknown"),
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(prefix + sep)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def run_collection(ref, out, weights):
    from staged_release import apply_patch
    from gpu import execute, make_student_targets, compare_teacher, E34, E5
    from .teacher import FILES

    prior = Path.cwd() / "collector-code"
    prior.mkdir()
    source = ref / E34
    for name in ("teacher_infer.py", "recheck_teacher.py"):
        shutil.copyfile(source / name, prior / name)
    apply_patch(prior, "teacher")
    (prior / "evidence").symlink_to(source / "evidence", target_is_directory=True)
    (prior / "weights").symlink_to(weights, target_is_directory=True)
    logs = out / "teacher_e4"
    repeat = out / "repeat_e4"
    extra = out / "teacher_e5"
    job = Run(out / "collector-state")
    identity = dict(
        model_manifest=file_hash(weights / "source_manifest.json"),
        design=file_hash(source / "evidence/design.json"),
        collector=file_hash(prior / "teacher_infer.py"),
        repeat=file_hash(prior / "recheck_teacher.py"),
        additional=file_hash(ref / E5 / "src/score_qwen_teacher.py"),
        additional_design=file_hash(ref / E5 / "src/teacher_inputs.py"),
    )
    with job.open(identity):
        stages = [
            (
                "e4",
                logs,
                [
                    prior,
                    "teacher_infer.py",
                    "--weights",
                    weights,
                    "--inputs",
                    prior / "evidence",
                    "--output",
                    logs,
                    "--device",
                    "cuda",
                    "--batch",
                    "4",
                ],
            ),
            (
                "validation",
                repeat / "record",
                [
                    prior,
                    "recheck_teacher.py",
                    "--weights",
                    weights,
                    "--inputs",
                    prior / "evidence",
                    "--recorded",
                    logs,
                    "--output",
                    repeat,
                ],
            ),
            ("e5", extra / "scored", [out, ref / E5 / "src/score_qwen_teacher.py", prior, extra]),
        ]
        for name, folder, arguments in stages:

            def collect():
                for filename in ("teacher_logits.jsonl", "teacher_attempts.jsonl"):
                    recover_tail(folder / filename)
                execute(sys.executable, *arguments)
                paths = [out / FILES[name]]
                if name == "validation":
                    paths.append(repeat / "teacher_recheck.json")
                return {str(p.relative_to(out)): file_hash(p) for p in paths}

            receipts = job.case(["collect", name], collect)
            require(
                all(file_hash(out / p) == h for p, h in receipts.items()),
                "completed collector output changed",
            )
        e4 = out / FILES["e4"]
        e5 = out / FILES["e5"]
        target = make_student_targets(ref, e4, e5)
        pin(out / "student_training_design.json", target)
        comparison = dict(
            e4=compare_teacher(source / "evidence/teacher_logits_raw.jsonl", e4),
            e5=compare_teacher(ref / E5 / "results/teacher/teacher_logits.jsonl", e5),
        )
        pin(out / "reproduction_comparison.json", comparison)
        job.publish(dict(completed=list(FILES), report_digest=digest(comparison)))
