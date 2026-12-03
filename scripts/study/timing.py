"""Explicit future benchmark. Each condition gets its own state file and warm runtime."""

from collections import Counter
from pathlib import Path
import os
from . import reading, adapters
from .core import Run, require, file_hash, digest
from .statistics import Costs, schedule, cost_summary, timing_gate


def benchmark(rows, cfg, asset, run, io, clock=None):
    from tempfile import mkdtemp
    from .core import pin

    def trial():
        earlier = sorted(p.name for p in run.path.glob("timing-*") if p.is_dir())
        directory = Path(mkdtemp(prefix="timing-", dir=run.path))
        result = measure(rows, cfg, asset, directory, io, clock)
        result.update(
            trial=directory.name,
            superseded_trials=earlier,
            unrecorded_partial_attempts="unknown" if earlier else None,
        )
        pin(directory / "measurements.json", result)
        return result

    return run.case(["balanced-timing-protocol"], trial)


def measure(rows, cfg, asset, directory, io, clock=None):
    timeline = Costs(clock) if clock else Costs()
    require(
        all(r["role"] in ("development", "prospective", "calibration", "heldout_development") for r in rows),
        "timing requires a development cohort",
    )
    arms = cfg["arms"]
    if any(a.get("inference") for a in arms.values()):
        plan = cfg["routing_plan"]
        require(
            all(plan["gate"].get(k) for k in ("charts", "series", "waves", "signals", "signal_series"))
            and sorted((x["id"], x["image_sha"], x["parent"]) for x in plan["lineage"])
            == sorted((r["id"], r["image_sha"], r["parent"]) for r in rows),
            "inference benchmark needs the registered development inventory",
        )
    order = schedule(list(arms), cfg["seed"])
    runtime = None
    admission = None
    readers = {}
    outputs = {}
    completed = Counter()
    questions = Counter()
    exe = Path(os.environ.get("G3_OCR_EXECUTABLE", asset / "runtime/ocr/bin/tesseract"))
    require(rows and len({r["id"] for r in rows}) == len(rows), "invalid timing inventory")
    require(
        file_hash(exe) == cfg["ocr_sha256"]
        and file_hash(Path(os.environ["TESSDATA_PREFIX"]) / "eng.traineddata") == cfg["eng_sha256"],
        "OCR timing pin differs",
    )
    for rep, arm, phase in order:
        policy = arms[arm]
        labels = dict(arm=arm, phase=phase, rep=rep)
        if phase == "cold":
            if policy.get("inference") and admission is None:
                with timeline.stage("queue_wait", **labels):
                    admission = io["device"](cfg["hardware"])
            with timeline.stage("startup", **labels):
                readers[arm] = io["reader"](asset, exe)
                require(
                    digest(readers[arm].release_digest) == cfg["reader_digest"], "timed reader source differs"
                )
                if policy.get("inference"):
                    if runtime is not None:
                        import gc

                        runtime = None
                        gc.collect()
                    runtime = io["model"](adapters.student_spec(asset, cfg["model"]))
        engine = readers[arm]
        backend = runtime if policy.get("inference") else None
        if backend:
            backend.torch.cuda.reset_peak_memory_stats()
        demand = (
            None
            if "routing_policy" not in policy
            else set(map(tuple, cfg["routing_plan"]["demand"][policy["routing_policy"]]))
        )
        state = Run(directory / (arm + "-" + str(rep)), policy["suppress_writes"])
        require(arm.isidentifier(), "unsafe benchmark arm name")
        with state.open(dict(arm=arm, rep=rep, policy=policy)):
            rows_out = []
            for r in rows:
                try:
                    with timeline.stage("chart", **labels):
                        state.state(dict(id=r["id"], status="running"))
                        if r.get("availability") == "unavailable":
                            raise ValueError("registered render unavailable")
                        with timeline.stage("image_decode", **labels):
                            im = io["image"](r)
                        with timeline.stage("ocr", **labels):
                            q = reading.read_image(
                                im,
                                engine,
                                policy["reader"],
                                policy.get("padding", 0.25),
                                policy["share_preprocessing"],
                            )
                        if any(k["status"] == "ocr_failure" for k in q):
                            raise RuntimeError("timed OCR subprocess failed")
                        sent = [
                            k
                            for k in q
                            if (
                                (r["id"], k["task"]) in demand
                                if demand is not None
                                else not k["final"].strip()
                                and k["status"] not in ("ocr_failure", "chart_failure")
                            )
                        ]
                        for k in q:
                            state.state(dict(id=r["id"], status="running"))
                        if backend and sent:
                            questions[arm] += len(sent)
                            prompts = [cfg["prompts"][k["task"]] for k in sent]
                            if policy.get("batch") == "both" and policy.get("zoom", "full") == "full":
                                answers = backend.generate(im, prompts, cfg["max_new_tokens"])
                            else:
                                answers = [
                                    backend.generate(
                                        im.crop(k["bounds"]) if policy.get("zoom") == "crop" else im,
                                        [p],
                                        cfg["max_new_tokens"],
                                    )[0]
                                    for k, p in zip(sent, prompts)
                                ]
                            for k, v in zip(sent, answers, strict=True):
                                k["final"] = v
                        state.state(dict(id=r["id"], status="complete"))
                        rows_out.append([r["id"], q])
                        if all(k["final"].strip() for k in q):
                            completed[arm] += 1
                except (OSError, RuntimeError, TimeoutError, ValueError) as e:
                    rows_out.append([r["id"], dict(error=type(e).__name__)])
            for origin in (engine, backend):
                if origin:
                    timeline.events.extend(dict(e, **labels) for e in origin.costs.events)
                    origin.costs.events.clear()
            fingerprint = digest(rows_out)
            outputs[arm, rep] = fingerprint
            state.publish(dict(fingerprint=fingerprint, charts=len(rows)))
        origin = None
        backend = None
    report = cost_summary(timeline.events)
    base = cfg["baseline"]

    def warm(a):
        return next(r for r in report if (r["arm"], r["phase"], r["stage"]) == (a, "warm", "chart"))

    gates = {}
    for arm in arms:
        same = all(outputs[arm, i] == outputs[base, i] for i in range(6))
        gates[arm] = dict(
            equivalent=same,
            passes=timing_gate(warm(base), warm(arm), same),
            model_questions_per_completed_chart=questions[arm] / completed[arm] if completed[arm] else None,
        )
    return dict(
        events=timeline.events,
        summary=report,
        device_receipt=admission,
        gates=gates,
        order=order,
        completed_charts=dict(completed),
        model_questions=dict(questions),
    )
