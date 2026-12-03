# Evaluation results

Each chart contributes a maximum and a minimum question. A chart is fully correct only if both answers are correct. The two ChartQA cohorts overlap: the corrected cohort excludes a chart with a signed value and accounts for physical units when comparing annotated quantities. The rows below use the same archived predictions within each cohort.

| Cohort | Method | Questions correct/total | Charts with both correct/total |
|---|---|---:|---:|
| archived_97 | ocr | 171/194 | 83/97 |
| archived_97 | hybrid | 185/194 | 91/97 |
| archived_97 | qwen | 191/194 | 94/97 |
| corrected_96 | ocr | 172/192 | 84/96 |
| corrected_96 | hybrid | 186/192 | 92/96 |
| corrected_96 | qwen | 187/192 | 92/96 |

The hybrid routes blank OCR answers to the archived Qwen reader. Fourteen questions on eight charts triggered it in each cohort. On the corrected cohort, all six remaining hybrid errors had the correct bar position and a correct archived direct-model answer. The observed call count measures the routing policy; it is not a latency measurement.

## Publisher rendering

On 43 previously examined publisher charts, initial rendering yielded 59/86 correct questions and 24/43 fully correct charts. Publisher-font rendering yielded 66/86 and 28/43. Paired question changes were nine improvements and two regressions. Paired chart changes were six improvements and two regressions. These measurements use the existing 43 charts; the planned 57 new charts do not enter their denominators.

## Registered reader comparison

The registered comparison evaluated eight OCR variants on the same 43 previously examined charts. In development, the primary variant, `signed-25`, and the publisher-font incumbent each answered 48/64 questions correctly and got both answers right on 20/32 charts. On 11 held-out development charts from five other families, each scored 18/22 questions and 8/11 complete charts. The primary variant repaired zero complete charts and introduced zero regressions. The study retained the publisher-font incumbent. [Reader family scores for all eight variants](results/reference_v2/reader_family_scores.csv)

## Constrained assignment and retention

Across six fonts and all 24 permutations of A, B, C and D per font, independent glyph reading recovered both ends on 131/144 charts. One-to-one assignment recovered both ends on 144/144. All gains came from one font. The assignment rule assumes the four characters each occur exactly once.

On the corrected four-choice retention panel the native model and all 20 archived fits scored 113/118 each. This is a separate endpoint from free-text chart reading. Repeated fits on the same questions are not independent evaluation samples.

[ChartQA outcome rows](results/reference_v2/chartqa_scores.csv) · [Publisher pairs](results/reference_v2/publisher_scores.csv) · [Font permutations](results/reference_v2/font_permutations.csv) · [Retention by fit](results/reference_v2/retention_by_fit.csv)
