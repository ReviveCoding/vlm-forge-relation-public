# VLM-Forge-Relation

This edition [compares eight OCR variants](RESULTS_INDEX.md#registered-reader-comparison) on 43 previously examined publisher charts. On the 11-chart development holdout, `signed-25` and the publisher-font reader each answered both questions correctly on eight charts. The study retained the publisher-font reader.

A chart reader has to find an extreme bar and bind its position to the printed category. Getting the bar right can still produce the wrong answer. This repository evaluates those two decisions separately, tests when a blank OCR answer warrants a vision-language model call, and measures how four-category assignment changes paired accuracy.

The [companion scorecards](https://github.com/ReviveCoding/vlm-forge-relation/blob/1845fc3a84910b11c0bdd406ce1db26770d4f80e/RESULTS_INDEX.md#L10) document the shared ChartQA comparisons below.

## Results

On a unit-checked cohort of 96 four-bar ChartQA images, OCR answered 172 of 192 questions correctly. Calling the model on the 14 blank answers increased that to 186. Fully correct charts increased from 84 to 92 of 96. Running the model on every question scored 187 of 192 and the same 92 fully correct charts.

On 43 previously examined publisher charts, rendering the publisher font raised correctly answered questions from 59 to 66 of 86. Nine answers improved and two regressed. In a separate controlled test with one occurrence of each of four known characters, enforcing a one-to-one assignment raised fully correct charts from 131 to 144 of 144. The 13 gains occurred in one font. See [cohorts, denominators and comparisons](RESULTS_INDEX.md).

## Reproduce the scorecards

On Linux, use Python 3.11 or 3.12. The score verifier uses the standard library. It groups the released rows by chart ID and checks both answers, reconciles paired changes, and verifies the font permutations and the retention totals.

```bash
./g3 scorecards
./g3 status
./g3 preflight --package all --fixture
```

The preflight uses synthetic inputs. For the CPU test suite, create a virtual environment and install the versions used by CI.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements-ci.txt
PYTHONPATH=scripts:tests python -B -m unittest discover -s tests
```

## Study implementation

- [OCR corrections and abstention](scripts/study/reading.py) feed the [budgeted routing policies](scripts/study/routing.py).
- [Paired-chart objectives](scripts/study/binding.py), [student training and checkpoint recovery](scripts/study/learning.py), and [teacher allocation](scripts/study/teacher.py) support the learning experiments.
- [Evaluation panels](scripts/study/panels.py), [independent evaluation](scripts/study/final.py), and [block resampling](scripts/study/statistics.py) implement the final comparisons.
- `results/reference_v2/` contains outcome-level records. Images, model weights, free-text outputs and unopened evaluation material stay with their respective data holders.

For running the research pipeline with locally restored assets, see the [runtime and data requirements](REPRODUCTION.md). The scorecards describe historical measured cohorts. The registered prospective publisher and independent-family studies have separate admission and evaluation criteria.

## Technical report

[PDF, 6 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
