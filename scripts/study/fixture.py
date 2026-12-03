"""Standard-library fixtures for the regular study dispatcher, guarded by a process-local audit hook."""

from collections import Counter
from pathlib import Path
import os
import sys
import sysconfig
import tempfile
from .core import CONFIG, ROOT, TASKS, Run, file_hash, read, pin, require
from .workflow import BOUNDARIES, Inputs, execute
from . import contracts


def atlas():
    parents = [dict(id=str(i), values=[i + 2] * 4) for i in range(24)]
    roles = {r["id"]: "student_train" if i < 23 else "test" for i, r in enumerate(parents)}
    rows = [
        dict(slot=s, value=i + 2, source=str(i), role="student_train") for i in range(23) for s in range(4)
    ]
    questions = [
        dict(id="fixture", parent="p", sha="rgb", split="test", task=t, ocr=w, called=not w)
        for t, w in zip(TASKS, ["", "wrong"])
    ]
    return dict(parents=parents, roles=roles, slots=rows, questions=questions)


def row(i):
    return dict(
        id=str(i),
        series="s" + str(i % 18),
        wave="exposed",
        role="development",
        parent="p" + str(i),
        original_sha="o" + str(i),
        pixel_sha="px" + str(i),
        semantic_id="semantic" + str(i),
        status="admitted",
        accessible=True,
        reason="frozen_fixture",
    )


def programs():
    intake = dict(
        row(52),
        series="fresh",
        wave="prospective",
        language="en",
        standalone=True,
        common_scale=True,
        labeled=True,
        magnitudes=[1, 4, 3, 2],
    )
    questions = [
        dict(
            id="x",
            parent="p",
            role="development",
            task=t,
            zero="ab",
            final=" AB " if i else "",
            series="t",
            wave="exposed",
            orientation="h_bar",
            image_sha="fake",
        )
        for i, t in enumerate(TASKS)
    ]
    observations = [
        dict(id="a", view=0, task=t, arm="candidate", correct=True, status="completed") for t in TASKS
    ]
    comparison = dict(
        arms=["base", "candidate"],
        registry=[dict(id="a", group="s", views=[0], readable=True)],
        observations=observations,
        draws=8,
    )
    return {
        "p0": ("inventory", {}, {"inventory": ("development", atlas())}),
        "p1": (
            "enroll",
            dict(previous_admitted=43, reserved_series=["sealed"]),
            {
                "ledger": ("development", [row(i) for i in range(43)]),
                "candidates": ("intake", [intake, dict(intake, id="duplicate", series="other")]),
            },
        ),
        "p2": (
            "calibrate",
            {},
            {"regions_train": ("training", []), "regions_calibration": ("calibration", [])},
        ),
        "p3": (
            "plan",
            {},
            {
                "questions": ("blind", questions),
                "registry": (
                    "development",
                    [
                        dict(
                            id="x",
                            parent="p",
                            role="development",
                            wave="exposed",
                            image_sha="fake",
                            views=[0],
                            group="t",
                        )
                    ],
                ),
            },
        ),
        "p4": (
            "advance",
            {},
            {
                "seeds": (
                    "development",
                    {
                        str(i): dict(
                            heldout_paired_gain=0, retention_n=118, retention_gain=0, changed_labels_gain=0
                        )
                        for i in (17, 37)
                    },
                )
            },
        ),
        "p5": (
            "allocate",
            dict(seed=17, allocation="uniform"),
            {
                "parents": (
                    "training",
                    [dict(id=str(i), parent=str(i), role="training", views=[{}, {}]) for i in range(32)],
                )
            },
        ),
        "p6": ("analyze", {}, {"comparison": ("development", comparison)}),
    }


def guard(directory):
    counters = Counter()
    writes = set()
    code = ROOT / "scripts"
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()

    def audit(event, args):
        if event == "open":
            obj, mode, flags = args
            if not isinstance(obj, (str, bytes, os.PathLike)):
                return
            path = Path(os.fsdecode(obj)).resolve()
            write = (
                bool(flags & (os.O_CREAT | os.O_TRUNC | os.O_RDWR | os.O_WRONLY))
                if isinstance(flags, int)
                else False
            )
            if path.is_relative_to(directory):
                if write:
                    writes.add(str(path.relative_to(directory)))
                return
            if not write and (
                path == CONFIG
                or (path.is_relative_to(code) and path.suffix in (".py", ".pyc"))
                or path.is_relative_to(stdlib)
                and "site-packages" not in path.parts
                and "dist-packages" not in path.parts
            ):
                return
            event = "outside_write" if write else "outside_read"
        elif event in ("os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.link", "os.symlink"):
            paths = args[:2] if event in ("os.rename", "os.link", "os.symlink") else args[:1]
            if all(
                not isinstance(p, (str, bytes, os.PathLike))
                or Path(os.fsdecode(p)).resolve().is_relative_to(directory)
                for p in paths
            ):
                return
            event = "outside_mutation"
        elif event == "import" and args[0].split(".")[0] in {
            "torch",
            "transformers",
            "PIL",
            "requests",
            "huggingface_hub",
        }:
            event = "experiment_import"
        elif event not in ("socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
            return
        counters[event] += 1
        raise PermissionError("fixture boundary: " + event)

    # Disable before TemporaryDirectory cleanup (which may use fd-relative unlink).
    enabled = [True]
    sys.addaudithook(lambda event, args: audit(event, args) if enabled[0] else None)
    return counters, writes, enabled


def preflight(package):
    with tempfile.TemporaryDirectory(prefix="g3-offline-") as temp:
        directory = Path(temp).resolve()
        checks, writes, enabled = guard(directory)
        try:

            def denial(name):
                def fail(*args, **kwargs):
                    checks[name] += 1
                    raise RuntimeError("unexpected external adapter: " + name)

                return fail

            io = {name: denial(name) for name in BOUNDARIES}
            results = {}
            for k, (action, cfg, fixtures) in programs().items():
                if package not in ("all", k):
                    continue
                refs = {}
                for name, (role, data) in fixtures.items():
                    path = directory / (name + ".json")
                    pin(path, data)
                    refs[name] = dict(path=str(path), sha256=file_hash(path), role=role)
                inputs = Inputs(dict(inputs=refs))
                run = Run(directory / k, True)
                for repeat in range(2):
                    with run.open(dict(fixture=True, package=k, inputs=refs)):
                        observed = execute(k, action, cfg, inputs, run, directory / "forbidden-assets", io)
                        summary = contracts.publish(run, k, action, observed, inputs.used, True)
                        contracts.verify(run.path, summary)
                        run.publish(summary)
                result_checks = {
                    "p0": lambda r: r["atlas_slots"] == 92,
                    "p1": lambda r: r["counts"] == {"admitted": 44, "excluded": 1},
                    "p2": lambda r: r["method"] == "deterministic",
                    "p3": lambda r: not r["plan"]["ready"] and len(r["plan"]["mandatory"]) == 1,
                    "p4": lambda r: r["advance"] is False,
                    "p5": lambda r: sum(v["selected"] for v in r["allocation"]) == 8,
                    "p6": lambda r: r["overall"]["cells"]["repair"] == 1 and r["overall"]["ci"] is None,
                }
                require(result_checks[k](observed), "incorrect synthetic result: " + k)
                results[k] = dict(action=action, repeated=2, contracts_verified=True)
            require(not checks, "preflight crossed a protected boundary")
            from .routing import admission, cap
            from .binding import panel_size

            historical = read(CONFIG)["historical_receipt"]
            prior_gate = admission(
                historical["charts"],
                historical["series"],
                historical["flagged"],
                historical["flagged_series"],
                None,
            )
            return dict(
                historical_gate=dict(
                    origin="design recorded receipt",
                    conditions=prior_gate,
                    extra_cap=cap(historical["questions"]),
                    remaining=100 - historical["charts"],
                ),
                panel_metadata={k: panel_size(k) for k in ("smoke", "development", "independent")},
                packages=results,
                blocked_call_counts=dict(checks),
                adapter_calls={k: checks[k] for k in io},
                protected_writes=0,
                temp_files_written=len(writes),
                experimental_results=None,
            )
        finally:
            enabled[0] = False
