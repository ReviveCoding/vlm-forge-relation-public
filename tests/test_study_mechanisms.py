"""Metadata and manually specified arrays. Autograd uses two small CPU tensors, without optimization."""

import copy
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from study import core, routing, binding, learning, teacher, statistics, workflow


def questions(n):
    return [
        dict(
            id=str(i),
            series=str(i % 18),
            task=t,
            orientation="v_bar" if i % 4 else "h_bar",
            wave="prospective",
            image_sha=str(i),
            status="text",
            zero="other" if i < 5 and t == "max" else "label",
            final="" if i == 20 and t == "min" else "label",
            action_stratum="s",
            bounds=[1, 2, 3, 4],
        )
        for i in range(n)
        for t in core.TASKS
    ]


def publisher_inventory(n=100):
    rows = questions(n)
    registry = []
    for q in rows:
        wave = "exposed" if int(q["id"]) < 43 else "prospective"
        q.update(
            parent="parent-" + q["id"],
            pixel_sha=core.digest(["pixels", q["id"]]),
            wave=wave,
            series=wave + q["series"],
            role="development" if wave == "exposed" else wave,
        )
        if q["task"] == "max":
            registry.append(
                dict(
                    id=q["id"],
                    parent=q["parent"],
                    original_sha="o" + q["id"],
                    pixel_sha=q["pixel_sha"],
                    semantic_id="m" + q["id"],
                    image_sha=q["image_sha"],
                    role=q["role"],
                    wave=wave,
                    group=q["series"],
                    views=[0],
                )
            )
    return registry, rows


class Routing(unittest.TestCase):
    def test_demand_and_context(self):
        rows = questions(43)
        p = routing.decisions(rows, device=True)
        self.assertEqual((p["budget"], len(p["flags"]), p["ready"]), (4, 5, False))
        self.assertEqual(p, routing.decisions(rows[::-1], device=True))
        p = routing.decisions(questions(100), device=True)
        self.assertTrue(p["ready"])
        self.assertEqual(p["budget"], 10)
        self.assertEqual(len(p["extras"]["paired_equal"]), len(p["extras"]["single_equal"]))
        for arm, qs in p["extras"].items():
            self.assertLessEqual(len(qs), 10)
            self.assertFalse(set(qs) & set(p["mandatory"]))
        self.assertEqual(len(set(p["extras"]["paired"])), len(p["extras"]["random_paired"]))
        response = Mock(side_effect=["one", "two", TimeoutError()])
        context = dict(
            model_digest="model",
            processor_digest="proc",
            prompts=dict(max="upper", min="lower"),
            zoom="full",
            batch="single",
            decode={"method": "greedy"},
        )
        contexts = dict(a=context, b=context, c=dict(context, zoom="crop"), d=dict(context, batch="both"))
        with tempfile.TemporaryDirectory() as tmp:
            run = core.Run(Path(tmp) / "run")
            with run.open({"id": "test"}):
                demands = {arm: [("0", "max")] for arm in contexts}
                result = routing.infer_union(rows[:2], demands, contexts, response, run)
                self.assertEqual(
                    (result["attempts_this_invocation"], result["union_reuses"], result["failed"]), (3, 1, 1)
                )
                self.assertEqual(
                    routing.infer_union(rows[:2], demands, contexts, response, run)[
                        "attempts_this_invocation"
                    ],
                    0,
                )
        self.assertEqual(response.call_count, 3)

    def test_joint_action_companion_harm_and_oracle(self):
        rows = questions(20)
        for r in rows:
            r["action_stratum"] = r["id"]
        p = routing.decisions(rows)
        outcomes = {r["id"]: dict(keep=0.5, max=0.5, min=0.5, both=0.5) for r in rows}
        outcomes["2"].update(max=0.9, both=0.1)
        outcomes["3"].update(keep=0, max=0, min=0, both=1)
        result = routing.allocate(rows, p, outcomes)
        self.assertEqual(set(result["questions"]), {("3", "max"), ("3", "min")})
        self.assertEqual(routing.allocate(rows, p, {})["method"], "fixed_deskew")
        obs = [
            dict(
                id=i,
                action=a,
                role="development",
                full_counterfactual=True,
                stratum="s",
                both_correct=a == "both",
            )
            for i in (1, 2)
            for a in routing.ACTIONS
        ]
        self.assertEqual(routing.fit_actions(obs)["s"]["both"], 1)
        self.assertRaises(ValueError, routing.fit_actions, [dict(obs[0], role="final")])


class Correspondence(unittest.TestCase):
    def test_inventory_and_partition(self):
        self.assertEqual(
            [binding.panel_size(p)["charts"] for p in ("smoke", "development", "independent")],
            [96, 1152, 2304],
        )
        self.assertEqual(
            set(
                learning.partitions(
                    [dict(id="a", parent="p", family="f", role="training", views=[{"image_sha": "x"}])]
                )
            ),
            {"a"},
        )
        a = dict(id="a", parent="p", family="f", role="training", views=[{"image_sha": "x"}])
        self.assertRaises(ValueError, learning.partitions, [a, dict(a, id="b", role="development")])
        example = dict(id="i", mapping=[0, 1, 2, 3], values=[10, 9, 3, 7], slots=[0, 2], style="upright")
        self.assertEqual(binding.intervention(example, "relabel")["mapping"], [1, 2, 3, 0])
        self.assertEqual(binding.intervention(example, "reorder")["slots"], [3, 1])
        self.assertEqual(binding.intervention(example, "restyle")["slots"], example["slots"])
        self.assertEqual(
            binding.decode_structure(
                dict(status="unreadable", slots=[0, 1], scores=[[1, 0, 0, 0]] * 4), False
            ),
            [None, None],
        )

    def test_tiny_autograd_and_matched_controls(self):
        import torch

        self.assertEqual(torch.version.cuda, None, "use the installed CPU-only interpreter")
        ext = torch.tensor([[[0.8, 0.3, 0.2, 0.1], [0.1, 0.3, 0.2, 0.8]]] * 2, requires_grad=True)
        original = torch.eye(4) * 3
        perm = [2, 0, 3, 1]
        matched = torch.zeros((4, 4))
        matched[:, perm] = original
        slots = torch.stack([original, matched]).requires_grad_()
        truth = torch.tensor([list(range(4)), perm])
        target = truth[:, [0, 3]]
        args = (ext, slots, target, truth, perm)
        loss = binding.objective("D", *args)
        self.assertAlmostEqual(loss.item(), binding.objective("C", *args).item(), places=6)
        unaligned = torch.stack([original, original])
        self.assertGreater(
            binding.objective("D", ext, unaligned, target, truth, perm).item(),
            binding.objective("C", ext, unaligned, target, truth, perm).item(),
        )
        loss.backward()
        self.assertGreater(slots.grad.abs().sum().item(), 0)
        self.assertGreater(ext.grad.abs().sum().item(), 0)
        residual = torch.zeros_like(slots, requires_grad=True)
        e = binding.objective("E", *args, struct=slots.detach(), residual=residual, bound=0.25)
        zero = binding.objective("zero_residual", *args, struct=slots.detach(), residual=residual)
        self.assertEqual(e.item(), zero.item())
        e.backward()
        self.assertGreater(residual.grad.abs().sum().item(), 0)
        repeat = ext.repeat(1, 3, 1)
        self.assertAlmostEqual(
            binding.objective("B_repeat", *args, repetitions=repeat).item(),
            binding.objective("B", *args).item(),
            places=6,
        )
        self.assertRaises(ValueError, binding.objective, "B_repeat", *args)

    def test_student_fork_restores_every_state(self):
        import torch, numpy as np

        parameter = torch.nn.Parameter(torch.tensor([2.0]))
        # Test objects implement the state_dict protocol. No optimizer or scheduler update is run.
        opt = Mock()
        opt.state_dict.return_value = dict(moment=0.2)
        sch = Mock()
        sch.state_dict.return_value = dict(epoch=3)
        params = {"p": parameter}
        order = ["a", "b"]
        state = learning.snapshot(torch, params, opt, sch, order, 1, "frozen", [{"step": 1}], "cpu")
        stream = (random.random(), np.random.rand(), torch.rand(()).item())
        with tempfile.TemporaryDirectory() as tmp:
            receipt = learning.save_checkpoint(torch, Path(tmp) / "fork.pt", state)
            loaded = learning.checked_state(torch, receipt)
            with torch.no_grad():
                parameter.fill_(5.0)
            self.assertEqual(
                learning.load_state(torch, loaded, params, opt, sch, order, "frozen", "cpu")[0], 1
            )
            self.assertEqual(stream, (random.random(), np.random.rand(), torch.rand(()).item()))
            self.assertEqual(parameter.item(), 2.0)
            opt.load_state_dict.assert_called_once_with({"moment": 0.2})
            sch.load_state_dict.assert_called_once_with({"epoch": 3})
            self.assertRaises(
                ValueError, learning.load_state, torch, loaded, params, opt, sch, order[::-1], "frozen", "cpu"
            )
            del loaded["optimizer"]
            self.assertRaises(
                ValueError, learning.load_state, torch, loaded, params, opt, sch, order, "frozen", "cpu"
            )
            self.assertRaises(ValueError, learning.checked_state, torch, dict(receipt, sha256="different"))


class Teacher(unittest.TestCase):
    def test_budget_entropy_and_controls(self):
        rows = [dict(id=str(i), margin=i % 4, label_margin=i % 3, utility=i % 5) for i in range(32)]
        for policy, n in [("none", 0), ("uniform", 2), ("state", 2), ("utility", 2), ("full", 8)]:
            plan = teacher.assign(rows, policy, 17)
            self.assertEqual(plan, teacher.assign(rows, policy, 17))
            for k in range(4):
                self.assertEqual(sum(r["selected"] for r in plan if r["block"] == k), n)
        self.assertAlmostEqual(teacher.distribution([0] * 4, 1)["entropy"], 1.386294, places=5)
        self.assertEqual(teacher.advance(0, 0, True, True, 0.2), "nll_only")

    def test_completed_collection_tampering_and_repeats(self):
        originals = [str(i) for i in range(32)]
        rows = [
            dict(
                query_id=i,
                image_id=i,
                collection="e",
                code=0,
                rgb_sha=i,
                prompt_sha="p",
                letter_logits=[1.0, 0.0, 0.0, 0.0],
            )
            for i in originals
        ]
        rows.append(dict(rows[0], collection="repeat"))
        rows.append(dict(rows[0], query_id="unused", code=1))
        declared = [
            dict(
                r,
                response_digest=core.digest(r),
                repeat_of=["e", "0"],
                disposition="repeat_check"
                if r["collection"] == "repeat"
                else "training_target"
                if r["code"] == 0
                else "unused_for_training",
            )
            for r in rows
        ]
        good = teacher.validated_collection(rows, declared, originals, "c")
        self.assertEqual(good["counts"], {"repeat_check": 1, "unused_for_training": 1, "training_target": 32})
        self.assertRaises(ValueError, teacher.validated_collection, rows[:32], declared, originals, "c")
        changed = copy.deepcopy(rows)
        changed[0]["letter_logits"][0] = 0.9
        self.assertRaises(ValueError, teacher.validated_collection, changed, declared, originals, "c")

    def test_final_gate_read_order(self):
        class Spy:
            refs = {"sealed": {"sha256": "1" * 64}, "scoring_key": {"sha256": "2" * 64}}

            def __init__(self):
                self.calls = []

            def __call__(self, k, *roles):
                self.calls.append(k)
                if k == "lock":
                    return {"sha256": "changed"}
                raise AssertionError("sealed read")

        data = Spy()
        policy = {k: "x" for k in statistics.LOCK_FIELDS}
        policy.update(
            comparator="base",
            cap=0.05,
            claim_order=["one"],
            cohort_sha256="1" * 64,
            execution_sha256="3" * 64,
            key_sha256="2" * 64,
        )
        with self.assertRaises(ValueError):
            workflow.execute("p6", "confirm", dict(policy=policy), data, None, None)
        self.assertEqual(data.calls, ["lock"])


class Statistics(unittest.TestCase):
    def test_cells_bootstrap_and_coverage(self):
        reg = [dict(id=str(i), group="B" if i == 3 else "A", views=[0], readable=i < 2) for i in range(4)]
        rows = [
            dict(id=str(i), view=0, arm=a, task=t, status="completed", correct=b)
            for i, ab in enumerate([(1, 1), (0, 0), (0, 1), (1, 0)])
            for a, b in zip("xy", ab)
            for t in core.TASKS
        ]
        for r in rows:
            r["correct"] = bool(r["correct"])
        rows.pop()
        result = statistics.paired(reg, rows, ["x", "y"], draws=20)
        self.assertEqual(set(result["cells"].values()), {1})
        self.assertEqual((result["delta"], result["coverage"]), (0, 0.5))
        self.assertAlmostEqual(result["equal_group_delta"], -1 / 3)
        self.assertEqual(result["statuses"]["pending"], 1)
        self.assertAlmostEqual(result["leave_one_out"]["B"], 1 / 3)
        self.assertEqual(statistics.holm({"a": 0.01, "b": 0.03}), {"a": 0.02, "b": 0.03})
        self.assertTrue(1900 < statistics.planning()["charts"] < 2000)
        reg = [dict(id="one", group="F", views=[0, 1])]
        one = [
            dict(id="one", group="F", view=i, arm="c", task=t, status="completed", correct=True)
            for i in (0, 1)
            for t in core.TASKS
        ]
        self.assertEqual(
            statistics.paired(reg, one[:-1], ["b", "c"], "synthetic", draws=3)["cells"]["neither"], 1
        )

    def test_cost_clock_failures_and_boundary(self):
        time = iter([0, 1, 3, 6])
        cost = statistics.Costs(lambda: next(time))
        with cost.stage("forward", arm="a", phase="warm") as e:
            e["tokens"] = 5
        with self.assertRaises(TimeoutError), cost.stage("forward", arm="a", phase="warm"):
            raise TimeoutError
        row = statistics.cost_summary(cost.events)[0]
        self.assertEqual((row["tokens"], row["completed"], row["failures"], row["median"]), (5, 1, 1, 1.0))
        self.assertFalse(statistics.timing_gate(row, row, True))
        base = dict(completed=5, failures=0, median=10.0, p95=20.0)
        self.assertTrue(statistics.timing_gate(base, dict(base, median=9.5, p95=21.0), True))
        self.assertFalse(statistics.timing_gate(base, dict(base, median=9.5, p95=21.1), True))
        self.assertEqual(statistics.quantile([1, 3, 5], 0.95), 4.8)
        self.assertEqual(len(statistics.schedule(["a", "b", "c"], 8)), 18)
