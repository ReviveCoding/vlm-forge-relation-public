# Binding chart extrema to their printed labels

Technical report · vlm-forge-relation-public

A chart reader can locate the tallest bar and still return the wrong category. The study scores the maximum and minimum questions separately and then requires both to be correct on the same chart. A hybrid reader calls the vision-language model only when OCR returns a blank.

## Unit-aware cohort

The corrected ChartQA cohort contains 96 positive four-bar charts. The earlier cohort of 97 overlaps this set. The correction removes a signed-value chart and accounts for physical units in the annotations. Compare methods within the corrected cohort. Subtracting results between cohorts would mix reader performance with annotation changes.

| Reader | Correct answers | Both correct | Model calls |
| --- | ---: | ---: | ---: |
| OCR | 172/192 | 84/96 | 0 |
| Blank-only routing | 186/192 | 92/96 | 14 |
| Direct model | 187/192 | 92/96 | 192 |

The hybrid recovered 14 answers on eight charts while using 7.29% of the direct call count. The six remaining hybrid errors all had the correct bar position and a correct archived direct-model answer. Those errors are invisible to a blank-only rule. Equal totals of fully correct charts do not imply identical per-chart outcomes or equal runtime.

## Typography and assignment

On 43 previously examined publisher charts, matching the rendered font repaired nine answers and lost two, moving from 59 to 66 correct out of 86. In a controlled test, each of four known characters appeared exactly once. Enforcing a one-to-one assignment increased fully correct charts from 131 to 144 across six fonts and 24 permutations per font. All 13 gains came from one font. Duplicate or unknown labels violate the assignment assumption.

## Replay

Run `./g3 scorecards`. Group by cohort and chart ID before requiring both answers. Verify calls and paired changes from the archived rows. The four-choice retention panel is a separate evaluation. Its 20 repeated fits cannot be counted as independent chart samples.

## Source record

- [Project documentation at a8dc8c73c](https://github.com/ReviveCoding/vlm-forge-relation-public/blob/a8dc8c73cb9c3b4062b1b63846c28cb41ee6a4e8/README.md)
- [RESULTS_INDEX.md](https://github.com/ReviveCoding/vlm-forge-relation-public/blob/a8dc8c73cb9c3b4062b1b63846c28cb41ee6a4e8/RESULTS_INDEX.md)
- [results/reference_v2/summary.json](https://github.com/ReviveCoding/vlm-forge-relation-public/blob/a8dc8c73cb9c3b4062b1b63846c28cb41ee6a4e8/results/reference_v2/summary.json)
- [results/reference_v2/chartqa_scores.csv](https://github.com/ReviveCoding/vlm-forge-relation-public/blob/a8dc8c73cb9c3b4062b1b63846c28cb41ee6a4e8/results/reference_v2/chartqa_scores.csv)
- [results/reference_v2/font_permutations.csv](https://github.com/ReviveCoding/vlm-forge-relation-public/blob/a8dc8c73cb9c3b4062b1b63846c28cb41ee6a4e8/results/reference_v2/font_permutations.csv)
