"""Versioned scientific outputs. File hashes bind the summary to the six output contracts."""

from pathlib import Path
from .core import file_hash, require, pin, unique, read

OUTPUTS = ("cohort", "scoring", "questions", "charts_groups", "training", "verification")


def owned_artifacts(directory, package, action, result):
    artifacts = {}

    def add(path, sha):
        path = Path(path).resolve()
        require(path.is_relative_to(directory.resolve()), "owned artifact outside run directory")
        key = str(path.relative_to(directory.resolve()))
        require(artifacts.setdefault(key, sha) == sha, "conflicting artifact digest")

    if (package, action) == ("p1", "render"):
        for row in result["renders"]:
            if row["status"] == "rendered":
                add(row["image"], row["image_sha"])
    if (package, action) == ("p4", "panel"):
        for row in result["inference"]:
            add(row["image"], row["image_sha"])
    if package == "p6" and action in ("confirm", "synthetic-confirm"):
        for name in (
            ("final-decisions.json", "final-predictions.json")
            if action == "confirm"
            else ("final-predictions.json",)
        ):
            add(directory / name, file_hash(directory / name))
    training = result.get("training")
    if training and training.get("selected_checkpoint"):
        for spec in [*training.get("checkpoints", []), training["selected_checkpoint"]]:
            add(spec["path"], spec["sha256"])
    if (package, action) == ("p5", "collect"):
        collection = Path(result["collection"])
        require("collection_freeze.json" in result["files"], "missing collection completion receipt")
        for name, sha in result["files"].items():
            add(collection / name, sha)
    return artifacts


def publish(run, package, action, result, used, fixture=False):
    questions = result.get("questions", [])
    if not isinstance(questions, list):
        questions = []
    rows = []
    for r in questions:
        require("id" in r and r.get("task") in ("max", "min"), "invalid question output")
        rows.append(
            dict(
                run=run.path.name,
                arm=r.get("arm", action),
                view=r.get("view", 0),
                image_sha=r.get("image_sha"),
                zero=None,
                final=None,
                slot=None,
                bounds=None,
                route_reason=None,
                status=r.get("status"),
                response=None,
                seconds=None,
                prediction=r.get("prediction"),
            )
            | r
        )
    unique(rows, lambda r: (r["run"], r["id"], r["view"], r["task"], r["arm"]))
    cohorts = result.get("cohort", result.get("ledger", []))
    blind = result.get("inference", result.get("blind", []))
    excluded = {
        "mapping",
        "slots",
        "gold",
        "expected",
        "text",
        "source_path",
        "category",
        "answers",
        "correct",
        "original",
        "magnitudes",
        "permutation",
    }
    require(all(not excluded.intersection(r) for r in blind), "scoring-only field in inference manifest")
    split_key = [
        {
            k: r[k]
            for k in (
                "id",
                "parent",
                "family",
                "role",
                "kind",
                "views",
                "permutation",
                "string_role",
                "geometry_role",
            )
            if k in r
        }
        for r in cohorts
        if "views" in r
    ]
    clean = []
    for r in cohorts:
        clean.append(
            {
                k: ([{"image_sha": v["image_sha"], "view": v["view"]} for v in val] if k == "views" else val)
                for k, val in r.items()
                if k not in excluded
            }
        )
    charts_groups = {
        k: result[k]
        for k in (
            "overall",
            "subsets",
            "counts",
            "registered",
            "readable",
            "admitted",
            "decision",
            "advance",
            "confirmed",
            "plan",
            "registry",
            "paired_counts",
            "demand",
            "cost_events",
            "companion_cells",
            "conditional_gates",
        )
        if k in result
    }
    payloads = dict(
        cohort=dict(registered=clean, inference=blind),
        scoring=dict(keys=split_key, rows=result.get("rows", [])),
        questions=rows,
        charts_groups=charts_groups,
        training=result.get("training"),
        verification=dict(
            package=package,
            action=action,
            synthetic=fixture,
            validated_inputs=used,
            owned_artifacts=owned_artifacts(run.path, package, action, result),
            question_count=len(rows),
            cohort_rows=len(cohorts),
            chart_count=len({r["id"] for r in rows}),
            run_id=run.path.name,
            unknown_partial_attempts="unknown",
            real_results=None if fixture else "see applicable output contracts",
        ),
    )
    for name, data in payloads.items():
        pin(run.path / (name + ".json"), data)
    # The detailed operation receipt also retains failures, nonselected items and diagnostic outputs.
    pin(run.path / "operation.json", result)
    hashes = {
        name: file_hash(run.path / (name + ".json")) for name in (*OUTPUTS, "operation", "protocol", "freeze")
    }
    return dict(package=package, action=action, run=run.path.name, synthetic=fixture, sha256=hashes)


def verify(directory, summary):
    require(
        set(summary["sha256"]) == set((*OUTPUTS, "operation", "protocol", "freeze")),
        "incomplete published operation",
    )
    for name, h in summary["sha256"].items():
        require(file_hash(directory / (name + ".json")) == h, "published artifact differs: " + name)
    for name, h in read(directory / "verification.json").get("owned_artifacts", {}).items():
        path = (directory / name).resolve()
        require(
            path.is_relative_to(directory.resolve()) and path.is_file() and file_hash(path) == h,
            "published payload differs: " + name,
        )
