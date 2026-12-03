"""Evaluate how chart readers select bars and identify their printed labels."""

import argparse
import json
import os
from pathlib import Path
from study.core import CONFIG, ROOT, Run, require, read, provenance, safe_output, digest
from study import contracts
from study.workflow import ACTIONS, Inputs, execute


def parser():
    p = argparse.ArgumentParser(
        prog="./g3",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Offline commands\n"
            "  scorecards    Verify all published results against the outcome tables.\n"
            "  status        Print the corrected ChartQA cohort totals.\n\n"
            "Commands with local assets\n"
            "  prepare, verify, baseline, cpu, ocr-pilot, binding, gpu-check, gpu-smoke, gpu\n"
            "  See REPRODUCTION.md for the required local resources."
        ),
    )
    top = p.add_subparsers(dest="command", required=True)
    dry = top.add_parser("preflight", help="check the registered phases using synthetic fixtures")
    dry.add_argument("--package", type=str.lower, choices=["all", *ACTIONS], default="all")
    dry.add_argument("--fixture", action="store_true", required=True)
    study = top.add_parser("study", help="inspect a study phase or execute a registered job")
    packages = study.add_subparsers(dest="package", required=True)
    for k, actions in ACTIONS.items():
        sub = packages.add_parser(k)
        sub.add_argument("action", choices=actions)
        sub.add_argument(
            "--template", action="store_true", help="print a JSON job template without opening inputs"
        )
        sub.add_argument("--job", type=Path)
        sub.add_argument("--output", type=Path)
        sub.add_argument("--run")
        sub.add_argument(
            "--asset-root", type=Path, default=os.environ.get("G3_ASSET_ROOT", ROOT / "assets")
        )
        sub.add_argument("--execute", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "preflight":
        from study.fixture import preflight

        return preflight(args.package)
    if args.template:
        require(not args.execute, "template and execution are exclusive")
        from study.templates import recipe

        return recipe(args.package, args.action, args.asset_root)
    require(args.job and args.run and args.output, "supply --job, --run and --output")
    if not args.execute:
        return dict(
            package=args.package,
            action=args.action,
            execute=False,
            job_opened=False,
            output=str(args.output / args.run),
        )
    job = read(args.job)
    require(
        job["package"] == args.package and job["action"] == args.action and job.get("version") == 1,
        "wrong job schema or action",
    )
    cfg = job["config"]
    asset = args.asset_root.resolve()
    require(job.get("seed", 20261127) == cfg.get("seed", 20261127), "job/config seed differs")
    path = safe_output(asset, args.output, args.run)
    run = Run(path, cfg.get("suppress_writes", False))
    identity = provenance(asset, job, path)
    identity.update(
        run=args.run,
        action=args.action,
        package=args.package,
        config=cfg,
        inputs=job.get("inputs", {}),
        asset_id=job["asset_id"],
        render_id=job["render_id"],
        policy_id=job["policy_id"],
        design=read(CONFIG)["design_sha256"],
    )
    from study.core import commit

    require(commit(asset) == job["asset_id"], "restored asset revision differs")
    from contextlib import ExitStack

    with ExitStack() as stack:
        if (args.package, args.action) == ("p1", "enroll"):
            import fcntl

            path.parent.mkdir(parents=True, exist_ok=True)
            campaign_lock = stack.enter_context((path.parent / ".g3-enroll.lock").open("a"))
            fcntl.flock(campaign_lock, fcntl.LOCK_EX)
        stack.enter_context(run.open(identity))
        inputs = Inputs(job)
        if (path / "summary.json").exists():
            summary = read(path / "summary.json")
            contracts.verify(path, summary)
            inputs.verify_consumed(read(path / "verification.json")["validated_inputs"])
            run.publish(summary)
            return dict(resumed_published=True, summary=str(path / "summary.json"))
        try:
            run.state(dict(status="running"))
            ready = path / "operation-complete.json"
            if ready.exists():
                sealed = read(ready)
                require(digest(sealed["result"]) == sealed["digest"], "invalid completed operation")
                result = sealed["result"]
                used = sealed["used"]
                inputs.verify_consumed(used)
            else:
                result = execute(args.package, args.action, cfg, inputs, run, asset)
                used = inputs.used
                from study.core import pin

                pin(ready, dict(result=result, digest=digest(result), used=used))
            summary = contracts.publish(run, args.package, args.action, result, used)
            contracts.verify(path, summary)
            run.publish(summary)
        except BaseException as exc:
            run.state(
                dict(
                    status="incomplete", error=type(exc).__name__, detail=str(exc), partial_attempts="unknown"
                )
            )
            raise
    return dict(summary=str(path / "summary.json"))


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
