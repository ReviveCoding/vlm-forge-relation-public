"""Materialize a job recipe without touching any data, asset, device or output directory."""

import os
from pathlib import Path
from .core import ROOT

# name:role pairs specify separately pinned input artifacts, read lazily by the operation.
INPUTS = {
    "p0": {"inventory": "", "handoff": ""},
    "p1": {
        "enroll": "candidates:intake",
        "render": "assets:intake",
        "reconcile": "",
        "manifest": "ledger:development renders:development",
        "queue": "review_candidates:development",
        "adjudicate": "queue:blind readers:blind decisions:blind",
        "score": "queue:blind adjudicated:blind predictions:predictions scoring_key:score registry:development",
    },
    "p2": {
        "calibrate": "regions_train:training regions_calibration:calibration",
        "read": "images:blind",
        "diagnose": "tables:development verified_columns:development",
        "compare": (
            "registry:development scoring_key:score reader_incumbent:development reader_signed:development "
            "reader_fixed:development heldout_registry:development heldout_scoring_key:score "
            "heldout_reader_incumbent:development heldout_reader_signed:development"
        ),
    },
    "p3": {
        "plan": "registry:development questions:predictions",
        "infer": "registry:development questions:predictions",
        "oracle": "registry:development questions:predictions oracle_outcomes:development",
    },
    "p4": {
        "roster": "panel_keys:training",
        "panel": "",
        "calibrate": "structure_grid:calibration trial_0:calibration trial_1:calibration trial_2:calibration trial_3:calibration",
        "temperature": "logits:calibration",
        "retention": "",
        "diagnose": "images:blind scoring_key:score",
        "initialize": "parents:training",
        "train": "parents:training",
        "evidence": "registry:development base_questions:development candidate_questions:development base_retention:development candidate_retention:development",
        "advance": "seed17:development seed37:development",
    },
    "p5": {
        "roster": "",
        "collect": "",
        "allocate": "parents:training",
        "probe": "parents:training",
        "value": "teacher_handoff:training registry:development "
        + " ".join(
            f"{a}_{name}:development"
            for a in ("hard", "smooth", "remap", "teacher")
            for name in ("receipt", "questions", "retention")
        ),
        "train": "parents:training probe_evidence:development",
        "advance": "probe_evidence:development teacher_handoff:training base_receipt:development candidate_receipt:development registry:development base_questions:development candidate_questions:development base_retention:development candidate_retention:development costs:development nll:development",
    },
    "p6": {
        "score": "registry:development predictions:predictions scoring_key:score",
        "analyze": "comparison:development",
        "plan": "",
        "cost": "images:blind",
        "synthetic-lock": "history:development history_selection:development roster:blind",
        "synthetic-confirm": "lock:lock history:development history_selection:development roster:blind sealed:final scoring_key:final_score",
        "lock": "development_gate:development",
        "confirm": "lock:lock development_gate:development sealed:final scoring_key:final_score",
    },
}


def recipe(pkg, action, asset):
    require_pin = "REPLACE_WITH_FROZEN_SHA256"
    base = Path(asset)
    inputs_dir = base / "inputs"
    runs_dir = Path(os.environ.get("G3_RUN_ROOT", "runs-local")).resolve()
    ref = base / "work/reference/G3_E6/data/training_source/weight_manifest.json"
    student = str(base / "work/models/student")
    model = dict(
        model=student,
        processor=student,
        model_manifest=str(ref),
        processor_manifest=str(ref),
        model_digest=require_pin,
        processor_digest=require_pin,
    )
    hardware = dict(
        queue_receipt=str(inputs_dir / "shared-queue.json"),
        device="0",
        min_free_mib=6500,
        max_temperature=80,
        max_idle_watts=75,
        queue_ttl_seconds=300,
        max_queue_wait_seconds=0,
    )
    prompts = {task: "g3q:publisher:" + task for task in ("max", "min")}
    context = dict(
        prompts=prompts,
        model_digest=require_pin,
        processor_digest=require_pin,
        zoom="full",
        batch="single",
        decode=dict(method="greedy", max_new_tokens=24),
    )
    historical = str(base / "runs/publisher_ocr_20261127_01")
    collection = str(runs_dir / "p5-collect/collection")
    reader = dict(
        arm="incumbent",
        padding=0.25,
        share_preprocessing=False,
        reader_digest=require_pin,
        ocr_sha256=require_pin,
        eng_sha256=require_pin,
    )
    study = dict(seed=17, arm="B", lr=0.0002, hardware=hardware, model=model)
    fork = dict(path=str(runs_dir / "p5-start-s17/step-00.pt"), sha256=require_pin)
    teach = dict(
        study,
        arm="P5",
        target="teacher",
        allocation="uniform",
        temperature=4.0,
        smoothing=0.1,
        relation=False,
        fork=fork,
        collection=collection,
        collection_digest=require_pin,
    )
    run_final = dict(
        hardware=hardware,
        model=model,
        reader_arm="incumbent",
        ocr_sha256=require_pin,
        eng_sha256=require_pin,
        reader_digest=require_pin,
        context=context,
        padding=0.25,
    )
    policy = dict(
        candidate="deskew",
        comparator="blank",
        endpoint="both_source",
        normalization="NFKC_casefold_alnum",
        visibility="all_admitted",
        strata=["group", "wave", "orientation"],
        cap=0.05,
        seed=20261127,
        cohort_sha256=require_pin,
        key_sha256=require_pin,
        development_sha256=require_pin,
        input_keys=dict(development_gate=["plan"], sealed=[], scoring_key=[]),
        execution_sha256=require_pin,
        claim_order=["deskew"],
    )
    configs = {
        "p0": {"handoff": dict(collection=collection)},
        "p1": {
            "enroll": dict(
                historical_directory=historical,
                previous_admitted=43,
                reserved_series=["REPLACE_WITH_RESERVED_SERIES"],
            ),
            "reconcile": dict(historical_directory=historical),
            "manifest": dict(
                condition="publisher-font",
                historical_directory=historical,
                historical_font_manifest_sha256="c3af538cb24df08df225582725339f0361e674b797876b5c9bdfe287ba80f1d7",
            ),
            "score": {},
        },
        "p2": {
            "read": reader,
            "diagnose": dict(column="text"),
            "compare": dict(arms=["incumbent", "signed"], alternative_arms=["fixed"]),
        },
        "p3": {
            "plan": dict(contexts=dict(default=context)),
            "infer": dict(hardware=hardware, model=model, contexts=dict(default=context)),
        },
        "p4": {
            "panel": dict(
                panel="development",
                family_roles={
                    str(i): ("calibration" if i in (0, 8) else "development" if i in (4, 9) else "training")
                    for i in range(12)
                },
                intervention="relabel",
                seed=20261127,
            ),
            "roster": dict(selection_seed=20261127, selection_policy="balanced"),
            "calibrate": dict(scales=[1.0, 2.0], bounds=[0.0, 0.25], tuning_budget=4),
            "temperature": dict(temperatures=[0.5, 1.0, 2.0]),
            "diagnose": dict(
                arm="native",
                alphabet="permutation",
                evaluation_role="development",
                max_new_tokens=24,
                hardware=hardware,
                model=model,
            ),
            "retention": dict(arm="native", model=model, hardware=hardware),
            "initialize": study,
            "train": study,
            "evidence": dict(seed=17, decoders=dict(base="direct", candidate="slot_head")),
        },
        "p5": {
            "collect": dict(
                hardware=hardware,
                model_path=str(base / "work/models/teacher"),
                model_manifest=str(
                    base / "work/reference/G3_E3_E4_Reproducible_Evidence/evidence/source_manifest.json"
                ),
            ),
            "allocate": dict(allocation="uniform", seed=17),
            "probe": dict(teach, allocation="full"),
            "value": dict(kind="synthetic", decoder="direct"),
            "advance": dict(decoders=dict(base="direct", candidate="direct"), cost_ratio_cap=1.0),
            "train": teach,
        },
        "p6": {
            "score": dict(arms=["blank", "deskew"], kind="real"),
            "plan": dict(scenario=dict(q=0.1, d=0.02, power=0.8, cluster_size=1, icc=0)),
            "lock": dict(policy=policy, execution=run_final),
            "confirm": dict(policy=policy, execution=run_final),
            "cost": dict(
                reader,
                seed=20261127,
                hardware=hardware,
                model=model,
                prompts=prompts,
                max_new_tokens=24,
                baseline="baseline",
                arms={
                    a: dict(reader="reread", share_preprocessing=a == "F10", suppress_writes=a == "F11")
                    for a in ("baseline", "F10", "F11")
                },
            ),
        },
    }
    if pkg == "p6" and action in ("synthetic-lock", "synthetic-confirm"):
        from . import binding

        native = dict(
            arm="native",
            alphabet="permutation",
            decoder="direct",
            prompts=list(binding.PROMPTS),
            model=model,
            hardware=hardware,
        )
        candidate = dict(
            native,
            arm="C",
            decoder="slot_head",
            checkpoint_identity=require_pin,
            checkpoint=dict(path=str(runs_dir / "p4-C-s17/step-32.pt"), sha256=require_pin),
        )
        configs["p6"][action] = dict(
            policy=dict(
                endpoint="all_four_extrema_correct",
                scoring="four_choice",
                bootstrap_seed=20261127,
                key_sha256=require_pin,
                sealed_sha256=require_pin,
                input_keys=dict(sealed=[], scoring_key=[]),
            ),
            execution=dict(seeds={"17": dict(base=native, candidate=candidate)}),
        )
    cfg = configs[pkg].get(action, {})
    refs = {}
    for item in INPUTS[pkg][action].split():
        name, role = item.split(":")
        refs[name] = dict(
            path=str(inputs_dir / f"{name}.json"), sha256=require_pin, role=role, key=[]
        )
    if pkg == "p6" and action in ("lock", "confirm"):
        refs["development_gate"]["key"] = ["plan"]
        if action == "confirm":
            refs["lock"]["key"] = ["lock"]
    if pkg == "p6" and action.startswith("synthetic-"):
        for name in ("history", "history_selection"):
            refs[name]["key"] = ["lineage"]
        if action == "synthetic-confirm":
            refs["lock"]["key"] = ["lock"]
    return dict(
        version=1,
        package=pkg,
        action=action,
        asset_id="79b152517f66a7cfdf3168d78b0920f1f430c10e",
        render_id="g3-design-v1",
        policy_id=f"g3-design-v1/{pkg}/{action}",
        seed=cfg.get("seed", 20261127),
        config=cfg,
        inputs=refs,
    )
