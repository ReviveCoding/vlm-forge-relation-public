"""Paired population endpoints, group-preserving uncertainty and timed-stage receipts."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from math import ceil, isfinite, sqrt
from random import Random
import re
from statistics import NormalDist, mean, median
import time

from .core import TASKS, digest, require, unique


def quantile(values, p):
    require(values and 0 <= p <= 1, "empty or invalid quantile")
    s = sorted(values)
    z = (len(s) - 1) * p
    i = int(z)
    return s[i] + (s[min(i + 1, len(s) - 1)] - s[i]) * (z - i)


def rate(rows):
    return sum(r["delta"] for r in rows) / len(rows) if rows else None


def cells(rows):
    return {k: sum(r["cell"] == k for r in rows) for k in ("both", "neither", "repair", "regression")}


def paired(registry, observations, arms, kind="real", seed=20261127, draws=2000):
    require(
        len(arms) == len(set(arms)) == 2 and kind in ("real", "synthetic") and draws >= 2,
        "invalid comparison",
    )
    units = unique(registry, lambda r: r["id"])
    parents = [r["parent"] for r in registry if r.get("parent") is not None]
    require(len(set(parents)) == len(parents), "one registered observation per parent is required")
    obs = unique(observations, lambda r: (r["id"], r["view"], r["task"], r["arm"]))
    require(
        all(k[0] in units and k[1] in units[k[0]]["views"] and k[2] in TASKS and k[3] in arms for k in obs),
        "unregistered observation",
    )
    results = []
    questions = []
    chart_views = []
    statuses = Counter()
    for i, r in units.items():
        views = r["views"]
        require(
            len(set(views)) == len(views) == (1 if kind == "real" else 2), "wrong number of registered views"
        )
        successes = {a: True for a in arms}
        for view in views:
            view_success = {a: True for a in arms}
            for t in TASKS:
                pair = []
                for arm in arms:
                    x = obs.get((i, view, t, arm), {})
                    status = x.get("status", "pending")
                    statuses[status] += 1
                    ok = status == "completed" and x.get("correct") is True
                    successes[arm] &= ok
                    view_success[arm] &= ok
                    pair.append(ok)
                questions.append(dict(id=i, group=r["group"], view=view, task=t, **contrast(*pair)))
            chart_views.append(contrast(*(view_success[a] for a in arms)))
        results.append(
            dict(
                id=i,
                group=r["group"],
                platform=r.get("platform") or "unrecorded",
                readable=r.get("readable", False),
                **contrast(*(successes[a] for a in arms)),
            )
        )
    grouped = defaultdict(list)
    for r in results:
        grouped[r["group"]].append(r)
    groups = sorted(grouped)
    rates = {g: rate(grouped[g]) for g in groups}
    boot = []
    equal = []
    if len(groups) >= 2:
        rng = Random(seed)
        for _ in range(draws):
            pick = rng.choices(groups, k=len(groups))
            boot.append(rate([r for g in pick for r in grouped[g]]))
            equal.append(mean(rates[g] for g in pick))

    def interval(v):
        return [quantile(v, 0.025), quantile(v, 0.975)] if v else None

    readable = [r for r in results if r["readable"]]

    def accuracy(rows):
        return {
            a: dict(
                correct=sum(r[column] for r in rows),
                denominator=len(rows),
                rate=mean(r[column] for r in rows) if rows else None,
            )
            for a, column in zip(arms, ("base", "candidate"))
        }

    return dict(
        registered=len(units),
        primary_accuracy=accuracy(results),
        question_accuracy=accuracy(questions),
        complete_chart_accuracy=accuracy(chart_views),
        readable_accuracy=accuracy(readable),
        cells=cells(results),
        delta=rate(results),
        equal_group_delta=mean(rates.values()) if rates else None,
        ci=interval(boot),
        equal_group_ci=interval(equal),
        groups={
            g: dict(n=len(v), small_sample=len(v) < 5, cells=cells(v), delta=rates[g])
            for g, v in grouped.items()
        },
        leave_one_out={g: rate([r for r in results if r["group"] != g]) for g in groups},
        few_groups=len(groups) < 10,
        coverage=len(readable) / len(results) if results else None,
        readable_delta=rate(readable),
        statuses=dict(statuses),
        platform_counts=dict(Counter(r["platform"] for r in results)),
        question_cells=cells(questions),
        questions=questions,
        units=results,
    )


def contrast(base, candidate):
    cell = ("both" if base else "repair") if candidate else ("regression" if base else "neither")
    return dict(cell=cell, delta=int(candidate) - int(base), base=base, candidate=candidate)


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    last = 0
    out = {}
    for j, k in enumerate(ordered):
        p = pvalues[k]
        require(isfinite(p) and 0 <= p <= 1, "invalid p-value")
        last = max(last, min(1, (len(ordered) - j) * p))
        out[k] = last
    return out


def planning(q=0.1, d=0.02, power=0.8, alpha=0.05, cluster_size=1, icc=0):
    require(
        0 < d <= q <= 1
        and q > d * d
        and 0.5 < power < 1
        and 0 < alpha < 1
        and cluster_size >= 1
        and 0 <= icc <= 1,
        "invalid power scenario",
    )
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    design = 1 + (cluster_size - 1) * icc
    n = ceil(z * z * (q - d * d) * design / (d * d))
    return dict(
        kind="planning_scenario",
        charts=n,
        groups=ceil(n / cluster_size),
        expected_delta=d,
        half_width=NormalDist().inv_cdf(1 - alpha / 2) * sqrt((q - d * d) * design / n),
    )


LOCK_FIELDS = (
    "candidate",
    "comparator",
    "endpoint",
    "normalization",
    "visibility",
    "strata",
    "cap",
    "seed",
    "cohort_sha256",
    "development_sha256",
    "claim_order",
)


def final_lock(policy):
    require(
        all(k in policy for k in LOCK_FIELDS)
        and policy["candidate"]
        in (
            "deskew",
            "paired",
            "horizontal",
            "actions",
            "random",
            "random_paired",
            "single_equal",
            "paired_equal",
        )
        and policy["comparator"] in ("blank", "deskew", "random")
        and policy["candidate"] != policy["comparator"]
        and policy["endpoint"] == "both_source"
        and policy["normalization"] == "NFKC_casefold_alnum"
        and policy["visibility"] == "all_admitted"
        and policy["cap"] == 0.05
        and policy["seed"] == 20261127
        and isinstance(policy["strata"], list)
        and "group" in policy["strata"]
        and len(policy["strata"]) == len(set(policy["strata"]))
        and set(policy["strata"]) <= {"group", "wave", "orientation", "modality", "platform"}
        and (
            policy["candidate"] not in ("horizontal", "actions")
            or re.fullmatch(r"[0-9a-f]{64}", policy.get("routing_sha256", ""))
        )
        and policy["claim_order"] == [policy["candidate"]]
        and set(policy.get("input_keys", {})) <= {"sealed", "scoring_key", "development_gate"}
        and all(
            isinstance(path, list) and all(type(k) in (str, int) for k in path)
            for path in policy.get("input_keys", {}).values()
        )
        and all(
            isinstance(policy.get(k), str) and re.fullmatch(r"[0-9a-f]{64}", policy[k])
            for k in ("cohort_sha256", "execution_sha256", "key_sha256", "development_sha256")
        ),
        "incomplete final lock",
    )
    return dict(policy=policy, sha256=digest(policy))


def confirm(receipt, policy, cohort_hash, stats, actual_extra, questions):
    require(
        receipt == final_lock(policy) and cohort_hash == policy["cohort_sha256"],
        "sealed policy/cohort mismatch",
    )
    return bool(stats["ci"] and stats["ci"][0] > 0 and actual_extra <= int(questions * policy["cap"]))


class Costs:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.events = []
        self.journal = None

    @contextmanager
    def stage(self, kind, **labels):
        start = self.clock()
        event = dict(stage=kind, **labels)
        if self.journal:
            import uuid

            event["attempt"] = uuid.uuid4().hex
            self.journal.write("physical_stage", status="started", **event)
        try:
            yield event
        except BaseException as exc:
            event.update(status="failed", error=type(exc).__name__)
            raise
        else:
            event["status"] = "completed"
        finally:
            event["seconds"] = self.clock() - start
            self.events.append(event)
            if self.journal:
                self.journal.write("physical_stage", **event)


def schedule(arms, seed, warm=5):
    require(warm == 5 and len(arms) == len(set(arms)) and arms, "invalid timing schedule")
    order = list(arms)
    Random(seed).shuffle(order)
    return [
        (i, a, "cold" if i == 0 else "warm")
        for i in range(warm + 1)
        for a in order[i % len(order) :] + order[: i % len(order)]
    ]


def cost_summary(events):
    grouped = defaultdict(list)
    for e in events:
        grouped[e["arm"], e["phase"], e["stage"]].append(e)
    summaries = []
    for (arm, phase, stage), items in sorted(grouped.items()):
        values = [r["seconds"] for r in items if r["status"] == "completed"]
        summaries.append(
            dict(
                arm=arm,
                phase=phase,
                stage=stage,
                n=len(items),
                completed=len(values),
                failures=len(items) - len(values),
                timeouts=sum(x.get("error") in ("TimeoutExpired", "TimeoutError") for x in items),
                median=median(values) if values else None,
                p95=quantile(values, 0.95) if values else None,
                tokens=sum(r.get("tokens", 0) for r in items),
                peak_memory=max((r.get("peak_memory", 0) for r in items), default=0),
            )
        )
    return summaries


def timing_gate(base, changed, equivalent):
    return bool(
        equivalent
        and min(base["completed"], changed["completed"]) >= 5
        and not (base["failures"] or changed["failures"])
        and base["median"] > 0
        and changed["median"] <= 0.95 * base["median"]
        and changed["p95"] <= 1.05 * base["p95"]
    )


def calibration_nll(logits, truth, temperature):
    from math import log, exp

    require(len(logits) == 4 and truth in range(4) and temperature > 0, "invalid four-choice calibration")
    z = [v / temperature for v in logits]
    m = max(z)
    return m + log(sum(exp(x - m) for x in z)) - z[truth]


def temperature_fit(rows, grid):
    require(
        rows and grid and all(r["role"] == "calibration" for r in rows),
        "temperature needs calibration families",
    )
    loss = lambda t: mean(calibration_nll(r["logits"], r["truth"], t) for r in rows)
    t = min(grid, key=loss)
    return dict(
        temperature=t,
        nll=loss(t),
        unscaled_nll=loss(1.0),
        families=sorted({r["family"] for r in rows}),
        trials=len(grid),
    )
