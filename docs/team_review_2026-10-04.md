# Team integration review — October 4, 2026

Reviewed the eight commits after `351f1e2`, through `1566d05`. This is a source and saved-output review, not a rerun of Ethan's GPU experiments or an independent verification of Drive artifacts.

## What is already implemented

| Contribution | Current state |
| --- | --- |
| `phase1_colab.ipynb` and foundation modules | Two-seed, 100-epoch backbone pipeline; separate train/validation/calibration/test; new corruption-severity plot and readable accuracy table |
| `baselines.py` | Maximum softmax probability and predictive entropy |
| `temperature_scaling.py` | Scalar temperature fitting with LBFGS |
| `metrics.py` | Ranked risk–coverage curve and trapezoidal AURC |
| `SDM_dataexplore _ethan_10-1.ipynb` | 112 cells: EDA, a separate 12-epoch backbone, MSP/OOD visuals, feature caching, `reexpress-sdm==0.4.8` adaptor training, clean-test diagnostics, nested and random class-subset experiments |

Ethan has already implemented the smaller-class SDM experiment we discussed. Do not duplicate it by immediately training CIFAR-10. His 10-class runs use subsets of CIFAR-100 and its frozen 100-class representation; they are not CIFAR-10 experiments.

## Findings from Ethan's saved outputs

Notebook section numbers below refer to the section comments/titles in the notebook.

- Section 7: the separate 12-epoch backbone reaches **58.02% clean test accuracy**. An MSP threshold calibrated for approximately 80% clean coverage accepts 79.75% of clean test inputs, with 67.21% accepted accuracy. It also accepts **43.14% of SVHN** and **60.61% of Gaussian-noise severity-5 inputs**; accepted corrupted accuracy is only **13.43%**. This threshold targets coverage, not 95% accuracy.
- Section 9.14B: full 100-class SDM test accuracy is **51.25%**. The positive `q_prime` rate is **46.45%**, but `centroid_region_alpha > 0` coverage is **0%**. Zero admissions means accepted accuracy is undefined, not perfect accuracy.
- Section 9.23: the first five-class diagnostic accepts **203/500 inputs (40.6%)**, with no observed accepted errors. Overall adaptor accuracy is 87%. Correct accepted predictions divided by all test inputs is only 40.6%, illustrating why accuracy must be reported with coverage and recall.
- Sections 10.12–10.13: three random 10-class subsets show mean accepted accuracy **98.79%** and mean coverage **50.63%**. These means are across different class subsets, not two independent backbone training seeds.
- Section 10.15: random 20/30/40-class subsets have mixed outcomes, with zero-coverage runs and some nonzero-coverage runs. All three random 50-class runs have zero coverage. This supports investigating sensitivity to class composition and class count, not claiming that class count alone caused the failure.

The admission rule in these summaries is **`centroid_region_alpha > 0`**, not **`alpha >= 0.95`**. Do not describe the observed 98–100% accepted accuracies as proof of a calibrated 95% guarantee. Some admitted regions have recorded alpha levels below 0.95. Package semantics and the intended admission rule need verification before any guarantee claim.

## Comparability and methodological issues

1. **Different backbone experiments.** Hillary's saved run reports 75.34% ± 0.20 percentage points after 100 epochs across two seeds; Ethan's uses 12 epochs and a separate torchvision model. Their splits (40k/5k/5k versus 45k/5k), preprocessing constants, architectures/state-dict layouts, and caches differ. Do not combine these rows into a controlled method comparison or load one checkpoint into the other architecture without an explicit adapter.
2. **Calibration is reused for backbone selection in Ethan's notebook.** Section 7 selects the best checkpoint using the same calibration split later supplied to SDM. For the shared benchmark, prefer the existing foundation's separate validation set and reserve calibration for reliability fitting. Do not assume splitting labels afterward undoes prior checkpoint selection.
3. **An SDM adaptor changes the classifier.** Report backbone and adaptor overall accuracy separately. Then compare confidence scoring and acceptance on an explicitly defined predictor. Otherwise the effect of changing predictions is mixed with the effect of rejecting them.
4. **Subset variability is not training-seed variability.** `run_random_subset_experiment` uses its `seed` to select classes; it does not explicitly pass that value as the SDM model-training seed. Separate class selection, backbone seed, and adaptor randomness in reports.
5. **Missing downstream analysis.** The reviewed SDM sections score clean test inputs and class subsets. They do not yet provide an SDM-vs-baselines corruption/OOD benchmark, per-class recall after abstention, or a common comparison at matched coverage. The notebook's `is_ood` rate on clean CIFAR is a model flag rate, not performance on a separately labeled OOD dataset.
6. **Caches need stronger provenance.** Several runs load existing artifacts based on file existence; the representation fingerprint is a constant string. Include checkpoint hash, split/sample IDs, selected classes, normalization, package version, and configuration in cache validation before sharing/reusing results.
7. **Metric conventions need agreement.** Entropy is larger for less reliable predictions, whereas `risk_coverage_curve` sorts larger scores first: pass **negative entropy**. Current AURC integrates from coverage `1/N` to 1; document that convention. Tied scores can be split in the ranked curve, whereas a threshold accepts/rejects tied values together. Do not infer a deployable threshold directly from arbitrary ranked prefixes.
8. **Exploratory test reuse.** Smaller-class choices have already been explored on the official test set. Label those results exploratory, freeze the next protocol on development data, and avoid presenting test-driven tuning as an untouched final evaluation.

## Concrete next work, without duplicating teammates

Suggested responsibilities; these are proposals, not assignments sent to teammates.

| Workstream | Proposed owner | Deliverable / completion check |
| --- | --- | --- |
| Corruptions and OOD | Hillary | Expand inference from three corruptions to the full available suite, keep standard and extra corruption groups labeled, reuse both existing backbone checkpoints; SVHN first, then choose another OOD dataset after overlap/preprocessing review |
| SDM diagnostics | Ethan | Reuse the existing adaptor code on the shared feature protocol; export predictions, q/d/q-prime, region alpha, selected-class maps, and sample IDs; investigate zero coverage with per-class calibration counts and confusion matrices |
| Common baseline evaluation | Third teammate | Integrate MSP, negative entropy, and temperature scaling into one evaluator; add centroid distance, tie-correct OOD metrics, and saved calibration thresholds; compare on the same predictor/features/splits |

First shared experiment: use the already available three corruptions plus SVHN and both foundation seeds. Produce a complete baseline table before paying for expanded extraction. In parallel, rerun a fixed small CIFAR-100 class subset with the SDM integration. Only introduce CIFAR-10 if a distinct dataset comparison is useful after these diagnostics.

For clean and corrupted inputs, export overall accuracy, accepted accuracy, accepted/error counts, coverage, per-class precision, and per-class recall with abstentions counted as misses. Include a confusion matrix with a rejection column and confidence intervals for accepted accuracy. Choose thresholds on calibration/development data, then freeze them across severity. Any per-condition retuning must be a separately labeled experiment.

For OOD, do not compute CIFAR classification accuracy against digit or unrelated dataset labels. Report OOD acceptance/rejection at the frozen calibration threshold, AUROC, and FPR95 with the positive-class convention explicitly stated. Keep detector-specific low-support flags separate from actual dataset membership.

## Validation and changes in this review

The new AURC tests failed locally with NumPy 2.4.6 because `np.trapz` is absent. Updated integration to use `np.trapezoid` when available and fall back to `np.trapz` on older NumPy, preserving the teammate's current AURC definition. All eight NumPy baseline/metric tests pass after this fix.

The full test suite could not run in the current local Python environment because PyTorch is missing; the prior temporary environment no longer exists. Phase 1 and temperature-scaling tests were therefore not revalidated in this review. No model training, dataset download, or new measured reliability result was produced. The team notebook and its saved outputs were preserved unchanged.
