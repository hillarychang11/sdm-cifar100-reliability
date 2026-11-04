# Teammate 2: corruption and OOD results

Updated November 3, 2026 from the completed two-seed ConvNeXt reliability exports. This supersedes the preliminary seed-0 report. The classifier is ImageNet-22k-pretrained ConvNeXt-Base fine-tuned on CIFAR-100. All four methods preserve the same classifier predictions. This evaluator measures baseline reliability and does not implement SDM.

## Protocol and sources

Seeds 0 and 1 use the shared 40,000 training / 5,000 validation / 5,000 calibration split and 10,000 official test images. Temperature fitting and threshold selection use disjoint classwise halves of calibration (2,500 examples each). Training features define centroids. Empirical accepted-accuracy targets are 90% and 95%, with at least 100 accepted calibration examples. Each fitted threshold stays fixed across clean, corruption, and SVHN evaluation.

Scope: Gaussian noise, motion blur, and JPEG compression at severities 1–5, plus 26,032 SVHN test images. SVHN labels are not CIFAR classification targets. AUROC treats ID as positive. FPR95 is OOD acceptance at a descriptive ROC operating point with at least 95% clean ID acceptance; this differs from rejection at a calibration-fitted accuracy target.

All summaries use arithmetic mean ± sample standard deviation across the two seeds. Percentage tables express the mean in percent and SD in percentage points. These SDs describe variation between two fitted models, not a confidence interval or independent repetition across test datasets.

Source exports: [manifest](../results/convnext_reliability_two_seed/manifest.json), [classification metrics](../results/convnext_reliability_two_seed/metrics.csv), [corruption accuracy](../results/convnext_reliability_two_seed/corruption_accuracy.csv), [OOD metrics](../results/convnext_reliability_two_seed/ood_metrics.csv), and [matched coverage](../results/convnext_reliability_two_seed/matched_coverage.csv). Checkpoint hashes and fitted policies are retained in the manifest.

## Clean classification and calibration transfer

Clean accuracy is 93.36% for seed 0 and 93.65% for seed 1: **93.505% mean, with 0.205 percentage-point sample SD**. The recovered seed-1 checkpoint is the 93.65% run, superseding older 93.57% summaries for this evaluation.

| Method | Accepted accuracy (%) | Coverage (%) | Accepted correct / all inputs (%) |
|---|---:|---:|---:|
| MSP | 94.95 ± 0.36 | 97.27 ± 0.58 | 92.36 ± 0.20 |
| Negative entropy | 94.87 ± 0.41 | 97.31 ± 0.76 | 92.32 ± 0.33 |
| Temperature-scaled MSP | 94.93 ± 0.45 | 97.19 ± 0.81 | 92.27 ± 0.33 |
| Centroid distance | 94.89 ± 0.67 | 95.88 ± 1.69 | 90.97 ± 0.96 |

At the 95% calibration target, all four methods miss 95% accepted accuracy on seed 0, while all four reach it on seed 1. None has a two-seed mean of 95%. The target is an empirical calibration rule and does not establish a test-set guarantee.

## Corruption accuracy by severity

| Corruption | Severity 1 (%) | Severity 2 (%) | Severity 3 (%) | Severity 4 (%) | Severity 5 (%) |
|---|---:|---:|---:|---:|---:|
| Gaussian noise | 83.36 ± 0.06 | 72.34 ± 0.32 | 61.03 ± 0.35 | 56.11 ± 0.14 | 50.59 ± 0.25 |
| Motion blur | 89.71 ± 0.25 | 84.55 ± 0.28 | 77.72 ± 0.61 | 78.24 ± 0.54 | 69.53 ± 1.11 |
| JPEG compression | 84.24 ± 0.07 | 77.20 ± 0.01 | 74.19 ± 0.11 | 70.97 ± 0.08 | 66.48 ± 0.22 |

Gaussian noise causes the largest degradation among these tested conditions. Motion blur severity 4 is slightly easier than severity 3 in both seeds, so the trajectory is not strictly monotonic. Severity numbers are defined within each corruption and need not represent equal perceptual difficulty across types.

## SVHN OOD detection

| Method | AUROC, ID positive | FPR95 (%) | SVHN rejection at 95% calibration target (%) |
|---|---:|---:|---:|
| MSP | 0.9521 ± 0.0030 | 31.95 ± 1.82 | 53.33 ± 2.76 |
| Negative entropy | 0.9597 ± 0.0030 | 26.12 ± 1.37 | 66.81 ± 1.17 |
| Temperature-scaled MSP | 0.9646 ± 0.0032 | 21.13 ± 1.63 | 68.92 ± 1.89 |
| Centroid distance | 0.9805 ± 0.0001 | 10.74 ± 0.27 | 86.14 ± 5.86 |

Centroid distance has the highest AUROC and lowest FPR95 in each seed. Its frozen-policy SVHN rejection is 82.00% in seed 0 and 90.28% in seed 1. Temperature-scaled MSP ranks second by AUROC/FPR95 in each seed. This ordering is consistent across the two runs, but does not establish robustness to OOD datasets beyond SVHN.

The 90% accuracy-target policies reject only 10.89–16.32% of SVHN on average across methods. They accept all threshold-calibration examples, whose accuracy already exceeds 90%. A permissive accuracy target therefore provides weak OOD rejection in this experiment.

## Frozen thresholds under severe corruption

Each row uses the method’s own clean-calibration 95% accuracy-target policy. Methods have different coverage here, so accepted accuracy alone cannot establish which score ranks errors best.

| Severity-5 corruption | Method | Accepted accuracy (%) | Coverage (%) |
|---|---|---:|---:|
| Gaussian noise | MSP | 63.50 ± 1.02 | 70.94 ± 2.94 |
| Gaussian noise | Negative entropy | 67.78 ± 1.49 | 64.26 ± 3.17 |
| Gaussian noise | Temperature-scaled MSP | 67.81 ± 1.51 | 64.18 ± 3.56 |
| Gaussian noise | Centroid distance | 81.26 ± 2.06 | 39.49 ± 5.69 |
| Motion blur | MSP | 77.53 ± 1.88 | 84.81 ± 1.57 |
| Motion blur | Negative entropy | 79.49 ± 1.92 | 81.16 ± 1.61 |
| Motion blur | Temperature-scaled MSP | 79.49 ± 2.04 | 81.09 ± 1.87 |
| Motion blur | Centroid distance | 85.72 ± 2.92 | 64.68 ± 4.73 |
| JPEG compression | MSP | 76.08 ± 0.94 | 81.20 ± 2.33 |
| JPEG compression | Negative entropy | 78.59 ± 1.04 | 77.21 ± 2.57 |
| JPEG compression | Temperature-scaled MSP | 78.49 ± 1.06 | 77.25 ± 2.81 |
| JPEG compression | Centroid distance | 84.32 ± 1.88 | 61.77 ± 5.36 |

All 120 corrupted evaluations at the 95% target (2 seeds × 15 corruption/severity conditions × 4 methods) have accepted accuracy below 95%. Centroid distance attains higher accepted accuracy at severity 5 while accepting fewer images. For Gaussian noise severity 5 it accepts about 39.49% at 81.26% accuracy, compared with MSP accepting 70.94% at 63.50% accuracy. That is a coverage tradeoff, not evidence of an equal-coverage advantage.

## Comparison at matched coverage

The following table fixes coverage at 90% using each test set’s ranked scores. It is a descriptive ranking diagnostic, not a threshold selected for deployment. Ties use expected random ordering. Discrete AURC is mean prefix risk over the full curve; lower is better.

| Test condition | Method | Accepted accuracy at 90% coverage (%) | Discrete AURC |
|---|---|---:|---:|
| Clean | MSP | 97.47 ± 0.03 | 0.0086 ± 0.0002 |
| Clean | Negative entropy | 97.43 ± 0.02 | 0.0087 ± 0.0002 |
| Clean | Temperature-scaled MSP | 97.37 ± 0.06 | 0.0094 ± 0.0003 |
| Clean | Centroid distance | 96.17 ± 0.21 | 0.0149 ± 0.0009 |
| gaussian noise severity 5 | MSP | 54.94 ± 0.47 | 0.2326 ± 0.0051 |
| gaussian noise severity 5 | Negative entropy | 54.86 ± 0.46 | 0.2307 ± 0.0055 |
| gaussian noise severity 5 | Temperature-scaled MSP | 54.86 ± 0.48 | 0.2311 ± 0.0062 |
| gaussian noise severity 5 | Centroid distance | 54.71 ± 0.37 | 0.2474 ± 0.0071 |
| motion blur severity 5 | MSP | 74.88 ± 1.01 | 0.1065 ± 0.0067 |
| motion blur severity 5 | Negative entropy | 74.87 ± 0.99 | 0.1065 ± 0.0067 |
| motion blur severity 5 | Temperature-scaled MSP | 74.87 ± 0.97 | 0.1081 ± 0.0071 |
| motion blur severity 5 | Centroid distance | 74.79 ± 1.30 | 0.1142 ± 0.0082 |
| jpeg compression severity 5 | MSP | 71.79 ± 0.26 | 0.1158 ± 0.0009 |
| jpeg compression severity 5 | Negative entropy | 71.83 ± 0.29 | 0.1150 ± 0.0011 |
| jpeg compression severity 5 | Temperature-scaled MSP | 71.78 ± 0.27 | 0.1156 ± 0.0013 |
| jpeg compression severity 5 | Centroid distance | 71.52 ± 0.13 | 0.1327 ± 0.0020 |

MSP has the lowest clean AURC in both seeds. Negative entropy has the lowest average AURC across the 15 corruption conditions in each seed, although the differences among probability-based scores are small. Centroid distance has higher AURC than all three probability-based scores on clean data and each severity-5 corruption in both seeds. Its SVHN advantage does not make it the best selective-classification method across these conditions.

## Limits and next work

These are two-seed baseline results across three corruption types and one far-OOD dataset. Pretraining overlap cannot be ruled out. Final metrics were checked against the supplied exports, but checkpoints, images, and raw per-example scores were not independently rerun. Per-class fairness/recall findings require per_class.csv, which was not supplied. Calibration ECE and reliability diagrams require the corresponding calibration metrics or raw probabilities.

The next shared experiment is a controlled comparison with SDM using checkpoint-matched representations, the same sample IDs and calibration/test splits, and an explicit admission rule. If the SDM adaptor changes predictions, report its classifier accuracy separately. Compare matched coverage as well as frozen-policy accuracy, coverage, and OOD rejection. Keep class-subset experiments labeled separately from the full 100-class benchmark. Broader corruption/OOD evaluation can follow after this common comparison.
