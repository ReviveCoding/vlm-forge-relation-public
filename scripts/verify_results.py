"""Replay the released chart, publisher, font and retention scorecards."""
import csv
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path

from reference_v2 import score

DATA = Path(__file__).resolve().parents[1] / "results" / "reference_v2"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_rows(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def binary(row, key):
    value = row[key]
    check(value in ("0", "1"), f"Invalid binary value in {key}")
    return int(value)


def chartqa(report):
    cohorts = defaultdict(list)
    splits = {}
    routing = {}
    for row in load_rows("chartqa_scores.csv"):
        for key in ("called", "ocr_correct", "hybrid_correct", "qwen_correct"):
            row[key] = binary(row, key)
        key = (row["id"], row["task"])
        check(not (row["called"] and row["ocr_correct"]), "Blank OCR answer marked correct")
        check(routing.setdefault(key, row["called"]) == row["called"],
              "Archived call assignment differs between cohort definitions")
        source = "qwen_correct" if row["called"] else "ocr_correct"
        check(row["hybrid_correct"] == row[source], "Fallback score disagrees with routed method")
        check(row["split"] in ("test", "validation"), "Unknown split")
        check(splits.setdefault(row["id"], row["split"]) == row["split"], "Chart crosses splits")
        cohorts[row["cohort"]].append(row)
    check(set(cohorts) == {"archived_97", "corrected_96"}, "Unexpected cohort labels")
    for name, rows in cohorts.items():
        check(score(rows) == report[name], f"Scorecard differs for {name}")
    old_ids = {row["id"] for row in cohorts["archived_97"]}
    new_ids = {row["id"] for row in cohorts["corrected_96"]}
    check(new_ids < old_ids and len(old_ids - new_ids) == 1, "Cohort exclusion changed")
    check(set(report["by_existing_split"]) == set(splits.values()), "Split summaries do not cover all rows")
    for split, expected in report["by_existing_split"].items():
        rows = [r for r in cohorts["corrected_96"] if r["split"] == split]
        check(score(rows) == expected, f"Corrected {split} scores differ")
    misses = [r for r in cohorts["corrected_96"] if not r["hybrid_correct"]]
    check(len(misses) == report["unresolved_questions"], "Residual question count differs")
    check(len({r["id"] for r in misses}) == report["unresolved_charts"], "Residual chart count differs")
    return sum(map(len, cohorts.values()))


def transitions(pairs):
    return {
        "repaired": sum(a == 0 and b == 1 for a, b in pairs),
        "regressed": sum(a == 1 and b == 0 for a, b in pairs),
    }


def publisher(expected):
    pairs = {}
    by_chart = defaultdict(dict)
    for row in load_rows("publisher_scores.csv"):
        key = row["id"], row["task"]
        check(key not in pairs, "Duplicate publisher chart/task")
        values = (binary(row, "initial_correct"), binary(row, "publisher_font_correct"))
        pairs[key] = values
        by_chart[row["id"]][row["task"]] = values
    complete = []
    for tasks in by_chart.values():
        check(set(tasks) == {"max", "min"}, "Incomplete publisher chart")
        complete.append(tuple(int(all(v)) for v in zip(tasks["max"], tasks["min"])))
    for i, name in enumerate(("initial", "publisher-font")):
        counts = {
            "registered_charts": len(complete),
            "registered_questions": len(pairs),
            "charts": sum(row[i] for row in complete),
            "questions": sum(row[i] for row in pairs.values()),
        }
        check(counts == expected[name], f"Publisher results differ for {name}")
    check(transitions(pairs.values()) == expected["question_transitions"], "Question changes differ")
    check(transitions(complete) == expected["chart_transitions"], "Chart changes differ")
    return len(pairs)


def fonts(expected):
    rows = load_rows("font_permutations.csv")
    design = {"".join(p) for p in permutations("ABCD")}
    seen = defaultdict(set)
    gain_fonts = set()
    independent = assigned = 0
    for row in rows:
        f, perm = row["font"], row["permutation"]
        check(perm not in seen[f], "Duplicate font/permutation")
        seen[f].add(perm)
        a, b = binary(row, "independent_both"), binary(row, "assigned_both")
        independent += a
        assigned += b
        if b > a:
            gain_fonts.add(f)
    check(all(perms == design for perms in seen.values()), "Incomplete permutation design")
    check(len(gain_fonts) == 1, "Font distribution of gains differs")
    check(dict(charts=len(rows), fonts=len(seen), independent_both=independent,
               assigned_both=assigned) == expected, "Constrained assignment differs")
    return len(rows)


def retention(expected):
    rows = load_rows("retention_by_fit.csv")
    fits = {r["fit"] for r in rows}
    check("native" in fits and len(rows) == len(fits) == expected["fits_including_native"],
          "Retention fits differ")
    for r in rows:
        for view in ("previous", "corrected"):
            check([int(r[view + "_correct"]), int(r[view + "_n"])] == expected[view],
                  f"Retention differs for {r['fit']}")
    return len(rows)


def reader_comparison():
    rows = load_rows("reader_family_scores.csv")
    arms = {"fixed-25", "fixed-50", "asymmetric-25", "shrink-25", "bounded-25",
            "signed-25", "reread-25", "geometry-25"}
    denominators = {"development": (13, 32), "heldout_development": (5, 11)}
    groups = defaultdict(dict)
    for row in rows:
        arm, role, family = row["arm"], row["role"], row["group"]
        check(arm in arms and role in denominators and family and family not in groups[arm, role],
              "Unknown or duplicate reader comparison row")
        counts = {k: int(row[k]) for k in ("charts", "both", "neither", "repair", "regression",
                                            "incumbent_questions", "candidate_questions")}
        n = counts["charts"]
        check(n > 0 and min(counts.values()) >= 0 and
              sum(counts[k] for k in ("both", "neither", "repair", "regression")) == n,
              "Invalid paired chart denominator")
        for questions, changes in (("incumbent_questions", "regression"), ("candidate_questions", "repair")):
            complete = counts["both"] + counts[changes]
            check(2 * complete <= counts[questions] <= n + complete, "Questions disagree with complete charts")
        groups[arm, role][family] = counts
    primary = "signed-25"
    for role, (families, charts) in denominators.items():
        reference = groups[primary, role]
        check(len(reference) == families and sum(r["charts"] for r in reference.values()) == charts,
              "Wrong reader study denominator")
        for arm in arms:
            block = groups[arm, role]
            check(block.keys() == reference.keys(), "Unmatched reader families")
            for family, r in block.items():
                base = reference[family]
                check((r["charts"], r["incumbent_questions"], r["both"] + r["regression"]) ==
                      (base["charts"], base["incumbent_questions"], base["both"] + base["regression"]),
                      "Incumbent scores differ across arms")
        check(all(r["repair"] == r["regression"] == 0 for r in reference.values()),
              "Registered primary comparison differs")
    check(groups[primary, "development"].keys().isdisjoint(groups[primary, "heldout_development"]),
          "Development and held-out groups overlap")
    return len(rows)


def main():
    report = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    return dict(chartqa_cohort_question_rows=chartqa(report),
                publisher_paired_questions=publisher(report["publisher_43"]),
                font_permutation_charts=fonts(report["constrained_fonts"]),
                retention_fits=retention(report["retention"]), reader_family_rows=reader_comparison())


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
