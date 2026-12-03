"""Four-choice retention is evaluated on its own corrected, pinned 118-question roster."""

from .core import TASKS, ROOT, digest, read, require, normalized, unique
from .adapters import image_file
from .questions import resolve as resolve_question
from .learning import install, checked_state, evaluation_identity


def roster_digest(asset):
    from reference_v2 import SIGNED

    manifest = read(asset / "work/reference/G3_E6/data/training_source/qwen_input.json")
    keys = sorted((i, task, sha) for i, sha, _ in manifest["ext"] if i != SIGNED for task in TASKS)
    require(len(keys) == len(set(keys)) == 118, "invalid historical retention roster")
    return digest(keys)


def matches_roster(rows, registered_digest):
    if not isinstance(rows, list) or len(rows) != 118:
        return False
    keys = []
    for row in rows:
        if not isinstance(row, dict):
            return False
        key = tuple(row.get(field) for field in ("id", "task", "image_sha"))
        if not all(isinstance(value, str) for value in key):
            return False
        keys.append(key)
    return digest(sorted(keys)) == registered_digest


def inventory(asset):
    from ocr_pilot import read_csv
    from reference_v2 import SIGNED

    corrected = unique(
        read_csv(asset / "results/reference_v2/predictions.csv"), lambda r: (r["id"], r["task"])
    )
    external = read(asset / "work/reference/G3_E6/data/training_source/qwen_input.json")["ext"]
    items = []
    for ident, image_sha, names in external:
        if ident == SIGNED:
            continue
        require(len(names) == 4 and len(set(map(normalized, names))) == 4, "ambiguous historical choices")
        for task, word in zip(TASKS, ("largest", "smallest")):
            r = corrected[ident, task]
            require(r["sha256"] == image_sha, "retention image identity differs")
            answers = list(map(normalized, names))
            index = answers.index(normalized(r["gold"]))
            choices = ", ".join(letter + ". " + name for letter, name in zip("ABCD", names))
            text = resolve_question("g3q:retention").format(word=word, choices=choices)
            folder = "test" if r["split"] == "test" else "val"
            items.append(
                dict(
                    id=ident,
                    task=task,
                    image=str(asset / "work/chartqa" / folder / "png" / (ident + ".png")),
                    image_sha=image_sha,
                    prompt=text,
                    truth=index,
                )
            )
    require(
        len(unique(items, lambda r: (r["id"], r["task"]))) == 118, "wrong corrected retention denominator"
    )
    return items


def evaluate(runtime, rows, cfg):
    torch = runtime.torch
    state = {}
    if cfg.get("checkpoint"):
        params = install(runtime, cfg["arm"] in ("E", "zero_structure", "structure", "zero_residual"))
        state = checked_state(torch, cfg["checkpoint"])
        require(
            state["cursor"] == 32
            and state["identity"] == cfg["checkpoint_identity"]
            and set(state["parameters"]) == set(params),
            "retention checkpoint mismatch",
        )
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state["parameters"][n].to(p.device))
    identity = evaluation_identity(runtime, cfg, state)
    out = []
    for row in rows:
        pred = None
        error = None
        try:
            with torch.inference_mode():
                z, _ = runtime.scores(image_file(row), [row["prompt"]])
            pred = int(z[0].argmax())
        except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
            error = type(exc).__name__
        out.append(
            dict(
                id=row["id"],
                task=row["task"],
                image_sha=row["image_sha"],
                arm=cfg["arm"],
                evaluation=identity,
                alphabet="four_choice",
                prediction=pred,
                correct=pred == row["truth"],
                status="completed" if error is None else "failed",
                error=error,
            )
        )
    return dict(
        questions=out, format="four_choice", registered=len(rows), correct=sum(r["correct"] for r in out)
    )
