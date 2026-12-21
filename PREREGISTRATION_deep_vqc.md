# Pre-registration: deep and highly entangled quantum models (follow-up analysis)

Written and committed to this repository **before** any result of this analysis was computed on the real data.
The commit that adds this file, and its date, are the record of that. Code: `src/deep_vqc.py`, `src/deep_vqc_aggregate.py`.

## Motivation

In the article, the variational quantum classifier (VQC) was run untuned (COBYLA, 80 iterations) and was clearly worse than
the classical models. A reviewer can reasonably object that a poorly optimised VQC says little about VQCs, and that deeper
circuits with more entanglement might find structure that the article's shallow circuits and the classical models missed.
This analysis tests that objection directly.

The data are the same as in the article (E-DAIC and the DASS-42 n = 400 sample). This is therefore a pre-specified
follow-up on known data, not a confirmatory test on new data.

## Hypothesis

H1: a deep or highly entangled quantum model, tuned as carefully as the classical models, outperforms at least one tuned
classical model on the same inputs (Holm-adjusted p < .05, mean difference > 0).

H0 (expected from the article's results and from the kernel-concentration and barren-plateau literature): no such
comparison is significant.

## Models (fixed)

* **VQC-T**: ZZ feature map (2 repetitions, all-to-all ZZ terms, input scaled by b), then L trainable layers
  (RY and RZ on every qubit, then a CNOT entangler), a final RY-RZ layer and a trainable linear read-out of
  <Z_q> on all six qubits. Full-batch Adam (learning rate 0.05, 150 epochs, binary cross-entropy), small-angle
  initialisation U(-0.1, 0.1), RandomState(13).
  Grid: L in {1, 2, 4, 6} x entangler in {linear, circular, all-to-all} x b in {0.5, 1} (24 settings).
* **QSVC-DEEP**: fidelity-kernel SVM with the ZZ feature map at r repetitions and the chosen ZZ entanglement.
  Grid: r in {1, 2, 3, 4} x entanglement in {linear, circular, all-to-all} x b in {0.1, 0.25, 0.5, 1} x C in {0.1, 1, 10, 100}
  (192 settings).
* **Classical references**: LR, SVM-RBF and MLP with the article's grids (8, 16 and 6 settings).

All models receive identical fold-internal inputs (SMOTE, standardisation, PCA to 6 components, min-max to [0, pi]),
and every hyperparameter is chosen by the article's inner stratified 5-fold CV on F1 (seed 99) inside every outer fold.
The quantum models receive larger grids than the classical ones, which favours the quantum side.

## Evaluation (fixed)

* Outer folds: the article's 5 x 5 repeated stratified CV (seeds 2026 + repeat) on E-DAIC depression, E-DAIC PTSD,
  DASS-42 depression and DASS-42 anxiety; the article's held-out split is reported descriptively.
* Primary comparisons: {VQC-T, QSVC-DEEP} x {LR, SVM-RBF, MLP} x 4 data sets x {F1, AUC} = 48.
* Test: Nadeau-Bengio corrected resampled t-test; Holm adjustment within each data set and metric (6 comparisons), as in
  the article. A global Holm adjustment over all 48 is also reported.
* Equivalence: TOST within +-0.05 (corrected 90% interval inside the margin).

## Optimizer ablation (secondary, fixed)

In every outer fold, the VQC-T architecture selected by inner CV is retrained on the outer training fold from the same
small-angle initialisation with five optimizers:

| Optimizer | Budget and settings |
|---|---|
| Adam | 150 steps, learning rate 0.05 (the primary VQC-T) |
| SGD with momentum | 150 steps, momentum 0.9, learning rate in {0.01, 0.05, 0.2, 0.5} chosen by the lowest training loss |
| L-BFGS-B | 150 iterations |
| COBYLA | 1,000 loss evaluations, initial step 0.5 (the article used 80) |
| SPSA | 300 iterations; c 0.2, alpha 0.602, gamma 0.101, step size calibrated to a first step of 2 pi / 10, blocking (Qiskit defaults) |

Settings that need a step size are fixed from training data only. Comparisons: each optimizer vs Adam (4) and each
optimizer-trained VQC-T vs LR, SVM-RBF and MLP (15), Holm-adjusted within each family, data set and metric. The ablation
uses the architecture chosen with Adam, so it measures how the optimizer changes a fixed model, not a separately tuned one.

## Decision rule

* H1 is supported if at least one comparison favours the quantum model with Holm-adjusted p < .05 (within data set and
  metric). The result is then reported with the global adjustment and the held-out split, and described as exploratory
  evidence that needs replication on new data, since the data were analysed before.
* Otherwise the null result of the article is extended to tuned, deep and highly entangled circuits.

## What will be reported whatever the outcome

All 48 primary comparisons; mean F1, AUC and balanced accuracy of every model; the depth, entanglement and number of
repetitions selected in each fold; the training loss; the mean off-diagonal value of the deep kernels (concentration);
and the gradient-variance diagnostic (`python src/deep_vqc.py --diag`: variance of the loss gradient over 50 random
initialisations for 1 to 12 layers, three entanglers, small-angle and uniform initialisation).

No model, grid, metric or comparison will be added, dropped or changed after results are seen. Any deviation will be
reported as such.
