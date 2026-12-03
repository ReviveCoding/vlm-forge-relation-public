"""Apply the reviewed diffs only to disposable code or source copied into a fresh run."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SCRIPTS = Path(__file__).resolve().parent
PATCHES = SCRIPTS / "release_patches"


def apply_patch(directory, name):
    patch = PATCHES / (name + ".patch")
    # Run directories can be nested inside a checkout. Apply paths relative to
    # the staging directory, independently of a parent repository's index.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(directory.resolve().parent)
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=directory,
                   env=env, check=True)


def stage_e34(source, destination):
    for item in source.iterdir():
        target = destination / item.name
        if item.suffix == ".py":
            shutil.copyfile(item, target)
        elif item.name in ("input", "evidence", "protocol.json", "diagnostic_addendum.json"):
            target.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    apply_patch(destination, "atlas")


def main():
    entry = Path(sys.argv[1]).resolve()
    if entry.name not in ("gpu.py", "reproduce.py"):
        raise ValueError("Unknown reproduction driver")
    with tempfile.TemporaryDirectory(prefix="g3-release-") as temp:
        stage = Path(temp)
        for name in ("gpu.py", "reproduce.py"):
            shutil.copyfile(entry.parent / name, stage / name)
        apply_patch(stage, "drivers")
        apply_patch(stage, "handoff")
        # Stock child processes inherit these two local helpers, including the
        # repeat teacher collector and subprocesses launched by the CPU kit.
        env = os.environ.copy()
        env["G3_ORIGINAL_KIT"] = str(entry.parent)
        # Archived children use assert for validation. Keep their checks enabled.
        env["PYTHONOPTIMIZE"] = "0"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SCRIPTS), env.get("PYTHONPATH"))))
        subprocess.run([sys.executable, str(stage / entry.name), *sys.argv[2:]], env=env, check=True)


if __name__ == "__main__":
    main()
