# Phase 3: class-error analysis and hierarchical head comparison

Open [phase3_hierarchy_colab.ipynb](../notebooks/phase3_hierarchy_colab.ipynb) in Colab. This phase follows the Phase 2 baseline evaluation. It uses the official CIFAR-100 superclass taxonomy to test whether a coarse-to-fine classifier head changes clean fine-class accuracy and recall.

## What it does

- Reuses each Phase 1 seed's saved 512-dimensional train, validation, and clean-test features. The ResNet-18 encoder remains frozen, so this does not retrain the backbone.
- Fits a flat 100-way linear head and a hierarchical head with a 20-way superclass classifier and one five-way fine-class expert per superclass.
- Selects each head's training epoch using validation fine-class accuracy. The clean test split is only used for the final comparison.
- Compares both new heads with the original Phase 1 ResNet predictions on the same clean test images.
- Exports accuracy, macro recall, per-class precision/recall, false-positive/false-negative counts, directed confusion pairs, and confusion matrices for both seeds.

The official taxonomy is fixed before test evaluation; the notebook does not choose superclass groupings from test errors. The flat-linear versus coarse-to-fine comparison isolates head structure on the same frozen representation. The original end-to-end ResNet is a useful reference, but it is not a matched head-only comparator.

## Run steps

1. Make sure the Phase 1 Drive folder contains `seed0/outputs/` and `seed1/outputs/`, each with a completion manifest and `train`, `val`, and `test_clean` features, labels, IDs, and clean-test logits. This notebook does not start backbone training if those files are absent.
2. Open the notebook, choose a GPU runtime, and run cells from the top. If Drive has multiple compatible Phase 1 runs, set `RUN_ROOT` explicitly to the intended one.
3. Review `phase3_hierarchy/summary_by_seed.csv`, `summary_mean_std.csv`, and `per_class_all_seeds.csv`, along with the per-seed confusion matrices and error-pair tables.

The expected CIFAR-100 train/test data may be downloaded to the temporary Colab runtime to verify that saved labels and sample IDs match the official dataset. Only the trained heads and compact reports are saved under the Phase 3 Drive output folder.

## Limits

This is a frozen-feature classifier-head experiment. It does not establish that end-to-end hierarchical training improves accuracy, and it does not evaluate the new predictor's calibration, selective prediction, CIFAR-100-C performance, or OOD rejection. Any observed changes are empirical; two seeds provide only a preliminary variability estimate. If the hierarchy looks useful, evaluate that changed predictor on corruptions and OOD data with thresholds fitted only on calibration data before making reliability claims.
