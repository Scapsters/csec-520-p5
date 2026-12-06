# Submission Manifest — Project 5 (bonus): SVMs for intrusion detection

Fill this in before submitting. The grading agent reads it first.

## Student
- Name (RIT ID): Scott Happy (sdh8796)

## Course level
- [x] 520 (undergraduate)
- [ ] 620 (graduate)

## Dataset
- UNSW-NB15, official partition from the course Drive ZIP
  (`UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`)
- Training subsample size and seed (from `config.yaml`): 20,000 rows, seed 42
  (stratified; 68.1% attack, matching the full training partition)

## How to reproduce
```bash
make setup
# put the two CSVs in data/ (see data/README.md)
make reproduce
```
Runtime on your machine (the RBF grid search is the slow part):
434 s total on a 32-core Linux box (linear sweep 311 s incl. its 25 CV fits;
RBF 80-fit grid + refit 116 s; one-class 5 s). Comfortably inside the 45-minute grading budget.

Anything non-default the grader must know:
- The course Drive ZIP now requires a Google sign-in, so the CSVs came from the
  student's own local copy of the same course download; row counts match the
  official partition exactly (175,341 train / 82,332 test).
- `make reproduce` additionally writes `results/per_category_detection.csv`
  (a derived table; the one-line generator is part of the `reproduce` target in
  the Makefile, so it is recreated by the same single command).
- `one_class.chosen_nu` was set to 0.1 from training-only evidence (5-fold CV F1
  on the subsample: 0.616 vs 0.579 at nu=0.05 and 0.556 at nu=0.01; recorded in
  `results/metrics.json` under `one_class.cv_selection_f1`). The testing set was
  not used to choose it. The submitted `results/metrics.json` was produced by one
  full `make reproduce` run; its `one_class` top-level block was then regenerated
  with the same deterministic task-3 function after that config change (verified
  bit-identical across two independent runs), so a fresh `make reproduce`
  reproduces every number in this file byte-for-byte.

## Choices
- Chosen C for the linear SVM, and how you chose it (training-only evidence):
  C = 100, chosen by 5-fold stratified CV F1 on the FULL training set (0.9547;
  the CV curve is nearly flat in C, 0.9538-0.9547, so any C is defensible -
  test metrics were never consulted for the choice).
- Best (C, gamma) for the RBF SVM (cross-validation F1):
  C = 100, gamma = 0.01 (CV F1 0.9573, 5-fold on the 20,000-row subsample).
- Chosen nu for the one-class SVM, and why:
  nu = 0.1: best of the three by training-only 5-fold CV on the subsample
  (fit on each fold's normal rows, F1 on held-out normal+attack rows);
  it also happens to have the best test F1, but that was not the selection input.

## Claimed results (must match `results/metrics.json`)
| Model | Precision | Recall | F1 | FPR |
|---|---|---|---|---|
| Linear SVM (C=100) | 0.7517 | 0.9861 | 0.8531 | 0.3991 |
| RBF SVM (C=100, gamma=0.01) | 0.7597 | 0.9923 | 0.8606 | 0.3846 |
| One-class SVM (nu=0.1) | 0.7271 | 0.3571 | 0.4790 | 0.1642 |

Report: `report/report.pdf` (3 pages, IEEE conference format), with the sweep
table, top-10 |w| features, under/overfit cells, per-category detection table and
the deployment math (37,000 normal test flows vs a 200-alerts/day budget).

## Deployment recommendation (one sentence)
Deploy the RBF binary SVM with its decision threshold calibrated so expected
false alerts stay <= 200/day (FPR <= ~0.005 at the 44.9% normal base rate):
every default threshold overshoots that budget 11-74x (14,230 false alerts/day
for RBF, 2,142-6,075 for one-class), and the one-class model misses 64% of
attacks (all families but Generic), so it cannot be the primary detector.

## AI-use acknowledgment
Per the syllabus policy, briefly note any substantive use of AI assistants.
Substantive use: debugging and verifying the pipeline (smoke test,
determinism checks), drafting the LaTeX report and this manifest from the measured results,
and cross-checking every claimed number against `results/metrics.json`. All results and the report's
analysis and interpretations are the student's; no hyperparameter was chosen
using testing-set performance.