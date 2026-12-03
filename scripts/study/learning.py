"""Matched student forks. Torch, the optimizer and the GPU are instantiated only by real jobs."""

from hashlib import sha256
from pathlib import Path
from random import Random
import os
import random
import tempfile

from . import binding, teacher
from .questions import resolve as resolve_question
from .core import digest, file_hash, pin, read, require, unique, settings
from .adapters import image_file


def partitions(rows):
    ids = unique(rows, lambda r: r["id"])
    families = {}
    images = {}
    parents = {}
    for r in ids.values():
        role = r["role"]
        require(
            role in ("training", "calibration", "development", "heldout_development", "retention", "final"),
            "unknown family role",
        )
        require(
            families.setdefault(r["family"], role) == role and parents.setdefault(r["parent"], role) == role,
            "family or parent crosses splits",
        )
        for v in r["views"]:
            require(images.setdefault(v["image_sha"], role) == role, "derived image crosses roles")
    return ids


def matched_order(rows, seed):
    require(
        seed in settings()["binding"]["seeds"]
        and len(rows) == settings()["binding"]["train_originals"]
        and len({r["parent"] for r in rows}) == 32
        and all(r["role"] == "training" and len(r["views"]) == 2 for r in rows),
        "expected 32 paired training parents",
    )
    order = sorted(rows, key=lambda r: r["id"])
    Random(seed).shuffle(order)
    return order


def structure_grid(scales, bounds, budget):
    from itertools import product
    from math import isfinite

    grid = list(product(scales, bounds))
    require(
        grid
        and len(set(grid)) == len(grid) == budget
        and all(isfinite(s) and s > 0 and isfinite(b) and b >= 0 for s, b in grid),
        "invalid structural tuning grid",
    )
    return grid


def select_structure_trials(trials, grid):
    options = structure_grid(grid["scales"], grid["bounds"], grid["tuning_budget"])
    scores = {}
    inventory = None
    student = None
    families = set()
    for r in trials:
        require(r["roles"] == ["calibration"], "trial selection requires calibration-only evaluations")
        ev = r["evaluation"]
        signature = [ev[k] for k in ("arm", "model", "processor", "seed", "step")]
        require(
            ev["step"] == 32 and ev["checkpoint"] and (student is None or student == signature),
            "unmatched structural training trial",
        )
        student = signature
        pair = tuple(r["structural_setting"])
        require(pair in options and pair not in scores, "unexpected structural trial or tuning budget")
        qs = [q for q in r["questions"] if q["arm"] == "structured"]
        ids = unique(qs, lambda q: (q["id"], q["view"], q["task"], q["image_sha"], q["group"]))
        require(ids and (inventory is None or inventory == set(ids)), "different calibration inventories")
        inventory = set(ids)
        families.update(q["group"] for q in qs)
        chart = r["paired_counts"]["structured"]
        scores[pair] = (chart["complete"], r["structured_slot_correct"])
    require(set(scores) == set(options), "incomplete structural trials")
    best = max(options, key=scores.get)
    return dict(
        scale=best[0],
        bound=best[1],
        families=sorted(families),
        grid=options,
        budget=len(options),
        trials=[
            dict(scale=s, bound=b, complete=scores[s, b][0], correct_slots=scores[s, b][1])
            for s, b in options
        ],
    )


def tune_structure(rows, scales, bounds, budget):
    options = structure_grid(scales, bounds, budget)
    require(
        len(options) == budget and rows and {r["role"] for r in rows} == {"calibration"},
        "unmatched calibration budget",
    )

    def score(pair):
        s, b = pair
        total = 0
        from math import tanh

        for r in rows:
            for prior, residual, truth in zip(r["scores"], r["residual"], r["mapping"], strict=True):
                total += max(range(4), key=lambda j: s * prior[j] + b * tanh(residual[j])) == truth
        return total

    chosen = max(options, key=score)
    return dict(
        scale=chosen[0],
        bound=chosen[1],
        budget=budget,
        families=sorted({r["family"] for r in rows}),
        grid=options,
    )


def install(runtime, head):
    torch = runtime.torch
    nn = torch.nn

    class Projection(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original
            self.A = nn.Parameter(
                torch.empty(4, original.in_features, device=original.weight.device, dtype=torch.float32)
            )
            self.B = nn.Parameter(
                torch.zeros(original.out_features, 4, device=original.weight.device, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.A, a=5**0.5)

        def forward(self, x):
            return self.original(x) + ((x.float() @ self.A.T) @ self.B.T).to(x.dtype)

    model = runtime.model
    model.requires_grad_(False)
    att = model.model.language_model.layers[-1].self_attn
    for name in settings()["binding"]["modules"]:
        setattr(att, name, Projection(getattr(att, name)))
    if head:
        width = att.q_proj.original.in_features
        model.add_module(
            "binding_residual", nn.Linear(width, 4, device=att.q_proj.A.device, dtype=torch.float32)
        )
        nn.init.zeros_(model.binding_residual.weight)
        nn.init.zeros_(model.binding_residual.bias)
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


STATE = ("parameters", "optimizer", "scheduler", "rng", "order", "cursor", "identity", "history")


def snapshot(torch, params, opt, scheduler, order, cursor, identity, history, device):
    import numpy as np

    rng = np.random.get_state()
    return dict(
        parameters={n: p.detach().cpu().clone() for n, p in params.items()},
        optimizer=opt.state_dict(),
        scheduler=scheduler.state_dict(),
        order=order,
        cursor=cursor,
        identity=identity,
        history=history,
        rng=dict(
            python=random.getstate(),
            numpy=[rng[0], rng[1].tolist(), *rng[2:]],
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
        ),
    )


def load_state(torch, state, params, opt, scheduler, order, identity, device):
    import numpy as np

    require(
        all(k in state for k in STATE)
        and state["identity"] == identity
        and state["order"] == order
        and 0 <= state["cursor"] <= len(order)
        and len(state["history"]) == state["cursor"],
        "incompatible or incomplete training state",
    )
    require(set(state["parameters"]) == set(params), "parameter inventory mismatch")
    rng = state["rng"]
    require((device == "cuda") == (rng["gpu"] is not None), "RNG device mismatch")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(state["parameters"][n].to(p.device))
    opt.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(rng["python"])
    alg, keys, pos, gauss, value = rng["numpy"]
    np.random.set_state((alg, np.array(keys, dtype="uint32"), pos, gauss, value))
    torch.set_rng_state(rng["cpu"])
    if device == "cuda":
        torch.cuda.set_rng_state(rng["gpu"])
    return state["cursor"], list(state["history"])


def save_checkpoint(torch, path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    staged = Path(f.name)
    try:
        if path.exists():
            raise ValueError("checkpoint already exists")
        sha = file_hash(staged)
        store = path.parent / "checkpoint-blobs"
        store.mkdir(exist_ok=True)
        blob = store / (sha + ".pt")
        if blob.exists():
            require(file_hash(blob) == sha, "checkpoint storage corruption")
        else:
            os.link(staged, blob)
        os.link(blob, path)
    finally:
        staged.unlink()
    receipt = dict(path=str(path), sha256=sha, cursor=state["cursor"], identity=state["identity"])
    pin(path.with_suffix(".json"), receipt)
    return receipt


def checked_state(torch, spec):
    require(file_hash(spec["path"]) == spec["sha256"], "checkpoint digest mismatch")
    return torch.load(spec["path"], map_location="cpu", weights_only=True)


def teacher_loss(torch, ext, truth, method, target, perm, temp, smoothing, relation):
    F = torch.nn.functional
    require(
        0 <= smoothing < 1 and temp > 0 and method in ("hard", "smooth", "remap", "teacher"),
        "invalid teacher control",
    )
    require(
        sorted(perm) == list(range(4)) and perm[int(truth[0, 0])] == int(truth[1, 0]),
        "invalid permutation target",
    )
    targets = F.one_hot(truth, num_classes=4).to(dtype=ext.dtype)
    if method == "smooth":
        targets = (1 - smoothing) * targets + smoothing / 4
    if method in ("remap", "teacher"):
        p = targets[0, 0].clone()
        if method == "teacher":
            require(target is not None, "selected teacher response missing")
            soft = torch.as_tensor(target["p"], device=ext.device, dtype=ext.dtype)
            require(
                soft.shape == (4,) and bool((soft >= 0).all()) and abs(float(soft.sum()) - 1) < 1e-5,
                "invalid teacher probabilities",
            )
            p = 0.5 * (p + soft)
        targets[0, 0] = p
        targets[1, 0, perm] = p
    hard = -(targets * F.log_softmax(ext, -1)).sum(-1).mean()
    if relation:
        original = ext[0].softmax(-1)
        related = ext[1].softmax(-1)[:, perm]
        hard = hard + (original - related).square().mean()
    return hard


def evaluation_identity(runtime, cfg, state):
    checkpoint = cfg.get("checkpoint")
    if checkpoint and "backbone" in state:
        require(
            state["backbone"] == [runtime.model_digest, runtime.processor_digest],
            "evaluation backbone differs",
        )
    if checkpoint and state.get("arm") is not None:
        require(state["arm"] == cfg["arm"], "requested arm differs from training checkpoint")
    require(checkpoint or cfg["arm"] == "native", "fitted evaluation needs a checkpoint")
    return dict(
        arm=cfg["arm"],
        model=getattr(runtime, "model_digest", None),
        processor=getattr(runtime, "processor_digest", None),
        checkpoint=checkpoint["sha256"] if checkpoint else None,
        step=state["cursor"] if checkpoint else None,
        seed=state.get("seed") if checkpoint else None,
    )


def train(runtime, rows, cfg, run, collection=None):
    import numpy as np
    from release_accounting import Journal

    torch = runtime.torch
    device = getattr(runtime, "device", "cuda")
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    parents = matched_order(list(partitions(rows).values()), seed)
    order = [r["id"] for r in parents]
    arm = cfg["arm"]
    p5 = arm == "P5"
    require(p5 or arm in binding.ARMS, "unknown student arm")
    head = arm in ("E", "zero_residual", "zero_structure", "structure")
    params = install(runtime, head)
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    identity = digest(
        dict(
            student=runtime.model_digest,
            processor=runtime.processor_digest,
            lr=cfg["lr"],
            seed=seed,
            parents=[
                {k: r[k] for k in ("id", "parent", "family", "role", "views", "permutation")} for r in parents
            ],
            head=head,
            prompts=cfg.get("prompts", binding.PROMPTS),
            rank=4,
            scheduler="constant",
        )
    )
    journal = Journal(run.path / "student_events.jsonl")
    history = []
    cursor = 0
    resume = "initial"
    # Complete checkpoint files are linked atomically. An interrupted unjournaled update is unknown.
    existing = sorted(run.path.glob("step-??.pt"))
    state_spec = cfg.get("fork")
    state = None
    if existing:
        last = existing[-1]
        sha = file_hash(last)
        blob = last.parent / "checkpoint-blobs" / (sha + ".pt")
        require(blob.exists() and blob.samefile(last), "unverified local checkpoint")
        receipt = last.with_suffix(".json")
        if receipt.exists():
            require(read(receipt)["sha256"] == sha, "local checkpoint receipt mismatch")
        state = checked_state(torch, dict(path=str(last), sha256=sha))
        if not receipt.exists():
            pin(receipt, dict(path=str(last), sha256=sha, cursor=state["cursor"], identity=state["identity"]))
        resume = "exact_local"
    elif state_spec:
        state = checked_state(torch, state_spec)
        resume = "exact_fork"
        if set(STATE) - state.keys():
            require(cfg.get("restart_incomplete") is True, "checkpoint lacks complete optimizer/RNG/cursor")
            state = None
            resume = "restart_from_initial"
    origin_cursor = 0
    if state is not None:
        cursor, history = load_state(torch, state, params, opt, scheduler, order, identity, device)
        if existing:
            origin_cursor = state.get("origin_cursor", 0)
        elif p5:
            # Both forks begin at the same restored cursor and consume one full further cycle.
            origin_cursor = (state.get("origin_cursor", 0) + cursor) % 32
            cursor = 0
            history = []
    fork_path = run.path / "fork.json"
    if fork_path.exists():
        fork_record = read(fork_path)
    else:
        fork_record = dict(mode=resume, cursor=origin_cursor, checkpoint=state_spec)
        pin(fork_path, fork_record)
    if p5 and origin_cursor:
        parents = parents[origin_cursor:] + parents[:origin_cursor]

    def save(step):
        state = snapshot(torch, params, opt, scheduler, order, step, identity, history, device)
        state["origin_cursor"] = origin_cursor
        state["seed"] = seed
        state["arm"] = arm
        state["backbone"] = [runtime.model_digest, runtime.processor_digest]
        if head:
            state["structural_setting"] = [cfg.get("scale", 1.0), cfg.get("bound", 1.0)]
        return save_checkpoint(torch, run.path / f"step-{step:02}.pt", state)

    require(
        not p5 or (cfg["target"] != "teacher" or collection is not None),
        "missing verified teacher collection",
    )
    if not existing:
        save(cursor)
    if cfg.get("initialize_only"):
        init = run.path / "step-00.pt"
        require(cursor == 0 and init.exists(), "initial state must start at zero")
        return dict(
            arm=arm,
            seed=seed,
            updates=0,
            selected_checkpoint=dict(path=str(init), sha256=file_hash(init)),
            identity=identity,
        )
    allocation = []
    selected = set()
    checkpoints = []
    for step in range(cursor, settings()["binding"]["updates"]):
        row = parents[step]
        perm = row["permutation"]
        if p5 and (step == cursor or step % 8 == 0):
            block = step // 8
            allocation_path = run.path / f"allocation-{block}.json"
            if allocation_path.exists():
                allocated = read(allocation_path)
            else:
                require(step % 8 == 0, "mid-block fork requires its frozen allocation")
                group = [dict(r) for r in parents[block * 8 : block * 8 + 8]]
                if cfg["allocation"] == "state":
                    with torch.inference_mode():
                        for member in group:
                            x = member["views"][0]
                            im = image_file(x)
                            scores, _ = runtime.scores(im, [cfg.get("prompts", binding.PROMPTS)[0]])
                            probs = scores[0].softmax(-1).tolist()
                            best = sorted(probs)
                            member["margin"] = best[-1] - best[-2]
                            require("label_margin" in member, "historical training margin missing")
                allocated = teacher.assign_block(group, cfg["allocation"], seed, block)
                pin(allocation_path, allocated)
            allocation.extend(allocated)
            selected = {r["id"] for r in allocated if r["selected"]}
        with journal.attempt("student_update", original=row["id"], step=step + 1):
            views = row["views"]
            images = [image_file(v) for v in views]
            yslots = torch.tensor([v["mapping"] for v in views], device=device)
            yext = torch.tensor([[v["mapping"][i] for i in v["slots"]] for v in views], device=device)
            require(
                yslots[1].tolist() == [perm[i] for i in yslots[0].tolist()]
                and views[0]["slots"] == views[1]["slots"],
                "paired chart geometry/mapping mismatch",
            )
            prompts = list(cfg.get("prompts", binding.PROMPTS))
            questions = prompts[:1] if arm == "A" else prompts * 3 if arm == "B_repeat" else prompts
            use_slots = not p5 and arm not in ("A", "B", "B_repeat")
            asked = questions + (list(binding.SLOT_PROMPTS) if use_slots else [])
            outputs = [runtime.scores(im, asked, features=head) for im in images]
            logits = torch.stack([v[0] for v in outputs])
            ext = logits[:, :2]
            if arm == "A":
                ext = ext.expand(-1, 2, -1)
            slots = logits[:, 2:6] if use_slots else ext[:, :1].expand(-1, 4, -1)
            receipt = dict(
                step=step + 1,
                parent=row["parent"],
                id=row["id"],
                family=row["family"],
                role=row["role"],
                views=[v["image_sha"] for v in views],
                prompt_exposures=len(asked) * 2,
                target_id=None,
            )
            if p5:
                target = None
                if row["id"] in selected and cfg["target"] == "teacher":
                    recorded = collection["targets"][row["id"]]
                    require(
                        sha256(images[0].tobytes()).hexdigest() == recorded["rgb_sha"]
                        and sha256(resolve_question(prompts[0]).encode()).hexdigest() == recorded["prompt_sha"],
                        "teacher and student input differ",
                    )
                    target = teacher.distribution(recorded["logits"], int(yext[0, 0]), cfg["temperature"])
                    receipt.update(
                        target_id=[recorded["collection"], recorded["query_id"]],
                        target_digest=recorded["response_digest"],
                        entropy=target["entropy"],
                        teacher_correct=target["hard_correct"],
                        disposition="reused",
                    )
                method = "hard" if cfg["target"] == "teacher" and target is None else cfg["target"]
                loss = teacher_loss(
                    torch,
                    ext,
                    yext,
                    method,
                    target,
                    perm,
                    cfg["temperature"],
                    cfg["smoothing"],
                    cfg["relation"],
                )
            else:
                struct = residual = None
                if head:
                    struct = torch.tensor(
                        [binding.pixel_structure(im)["scores"] for im in images], device=device
                    )
                    residual = runtime.model.binding_residual(torch.stack([v[1][2:] for v in outputs]))
                loss = binding.objective(
                    arm,
                    ext,
                    slots,
                    yext,
                    yslots,
                    perm,
                    struct,
                    residual,
                    cfg.get("bound", 1.0),
                    cfg.get("scale", 1.0),
                    logits if arm == "B_repeat" else None,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step()
            scheduler.step()
            receipt["loss"] = float(loss.detach())
            receipt["supervised_answer_tokens"] = len(asked) * 2
            receipt["consumed_queries"] = [receipt["target_id"]] if receipt["target_id"] else []
            history.append(receipt)
            cp = save(step + 1)
            if (step + 1) % 8 == 0:
                checkpoints.append(cp)
    end = run.path / "step-32.pt"
    return dict(
        arm=arm,
        updates=len(history),
        seed=seed,
        teacher_queries=0,
        mode=resume,
        order=order,
        history=history,
        trainable_parameters=sum(p.numel() for p in params.values()),
        identity=identity,
        checkpoints=[
            dict(path=str(p), sha256=file_hash(p))
            for p in sorted(run.path.glob("step-??.pt"))
            if int(p.stem[-2:]) % 8 == 0
        ],
        selected_checkpoint=dict(path=str(end), sha256=file_hash(end)),
        fork=state_spec,
        origin_cursor=origin_cursor,
        fork_record=fork_record,
        loss=cfg,
        allocation=[r for p in sorted(run.path.glob("allocation-*.json")) for r in read(p)],
    )
