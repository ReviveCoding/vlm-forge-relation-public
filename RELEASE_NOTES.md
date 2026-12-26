# Release notes

## Technical report · 25 December 2026

When to call a vision model for chart labels

Blank-only routing costs 14 calls for 14 additional correct answers over OCR. Going from the hybrid to the direct policy costs 178 more calls for one additional answer in aggregate. On the both-correct endpoint there is no aggregate gain from the second step.

The expanded edition includes “Which model calls can recover an answer?” and the supporting calculations (6 pages).

[PDF](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)

Build the PDF from the repository root with two runs of `pdflatex TECHNICAL_REPORT.tex`.
