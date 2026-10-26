# Teammate 2: corruption and OOD results

These results are transcribed from the completed `convnext_reliability_colab.ipynb` run stored in Drive at `sdm_cifar100/convnext_reliability_v1/`. That reliability evaluation used seed 0 only because seed 1's manifest and calibration/test exports were missing at the time. These remain preliminary single-seed reliability measurements, not a two-seed mean or variance estimate.

The evaluated classifier was the ImageNet-22k-pretrained ConvNeXt-Base fine-tuned on CIFAR-100. Clean test top-1 accuracy was **93.36%** (9,336/10,000). This is the classifier baseline; the notebook compares MSP, negative entropy, temperature-scaled MSP, and distance to the nearest training-class centroid. It does not implement SDM.

Seed 1 has now resumed from the checkpoint in Drive and completed epoch 20. The current recovered run selected best epoch 18, with **93.62% validation accuracy** and **93.65% clean test accuracy**. Its manifest and calibration/test exports passed verification. These are clean-classification results; seed-1 corruption and SVHN reliability results still need to be run.

## CIFAR-100-C accuracy by severity

| Corruption | Severity 1 | Severity 2 | Severity 3 | Severity 4 | Severity 5 |
|---|---:|---:|---:|---:|---:|
| Gaussian noise | 83.41% | 72.57% | 61.28% | 56.21% | 50.76% |
| Motion blur | 89.53% | 84.35% | 77.29% | 77.86% | 68.75% |
| JPEG compression | 84.19% | 77.20% | 74.12% | 71.02% | 66.64% |

Accuracy declined as corruption severity increased overall. Motion blur severity 4 was slightly higher than severity 3 (77.86% vs. 77.29%), so the trend is not strictly monotonic at every step.

## SVHN OOD detection

| Score | AUROC (ID positive) | FPR at 95% ID TPR |
|---|---:|---:|
| MSP | 0.9542 | 0.3066 |
| Negative entropy | 0.9618 | 0.2515 |
| Temperature-scaled MSP | 0.9669 | 0.1998 |
| Centroid distance | **0.9804** | **0.1094** |

Centroid distance was the strongest of the four tested scores for separating clean CIFAR-100 from SVHN in this run. At the frozen clean-calibration 95% target, the observed SVHN rejection rates were 51.38% (MSP), 65.98% (negative entropy), 67.56% (temperature-scaled MSP), and 82.00% (centroid distance).

## Selective accuracy finding

On the clean test set, none of the four score methods reached 95% accepted accuracy at its calibration-fitted 95% target: observed accepted accuracy ranged from 94.42% to 94.70%. This is evidence that the empirical calibration target did not transfer exactly to this test split; it is not a 95% guarantee. The result supports examining class-level errors and calibration behavior further.

## Limits and next work

The executed seed-1 resume notebook is archived at [`results/seed1_resume_export_executed.ipynb`](../results/seed1_resume_export_executed.ipynb). Rerun reliability evaluation with both seeds now that seed-1 exports are verified, then replace this preliminary single-seed report with the combined results. The benchmark covers three CIFAR-100-C corruptions and does not verify overlap between ImageNet-22k pretraining data and evaluation datasets. Keep these results labeled as baseline reliability comparisons, not SDM results or a deployment guarantee.
