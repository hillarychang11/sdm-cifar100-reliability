# ConvNeXt reliability evaluation

Open [convnext_reliability_colab.ipynb](../notebooks/convnext_reliability_colab.ipynb) in Colab and select a GPU. It evaluates the existing ConvNeXt-Base ImageNet-22k checkpoints under `MyDrive/sdm_cifar100/convnext_base_in22k/seed0` and `seed1`; it does not train either model again.

The notebook extracts training, calibration, and clean-test features/logits using the same 224-pixel bicubic resize and ImageNet normalization as fine-tuning. To reproduce the saved calibration/test logits, evaluation uses mixed precision and batch size 32, matching the fine-tuning notebook's inference export settings. It checks extracted calibration/test labels, IDs, and predicted classes against the completed accuracy run. Training features form class centroids. The calibration set is split into disjoint classwise halves: one fits scalar temperature, the other selects empirical 90% and 95% accepted-accuracy thresholds. Those thresholds remain fixed for all test, corruption, and OOD results.

The compared scores are maximum softmax probability, negative predictive entropy, temperature-scaled maximum softmax probability, and negative nearest-training-class-centroid distance. This is a baseline comparison; it does not implement the SDM adaptor. It reports clean and corrupted accuracy, selective accuracy/coverage, per-class precision/recall and false-positive/false-negative counts, risk-coverage curves and discrete AURC, calibration ECE, and SVHN AUROC/FPR95 plus rejection at calibration-fitted thresholds. CIFAR-100-C includes Gaussian noise, motion blur, and JPEG compression at severities 1–5.

## Resume and outputs

The 2.9 GB official CIFAR-100-C archive is downloaded to the runtime data folder and only the three requested arrays are extracted. If Colab disconnects and clears `/content`, the data download may need to run again. The evaluator uses the Stanford SVHN test download by default; if that host is unavailable, the notebook retrieves the same file from a Hugging Face dataset mirror and verifies torchvision's expected MD5 checksum. Complete extracted ID feature caches are saved under each seed's `reliability_features/` directory on Drive. Completed corruption/SVHN score caches and reports are saved under `MyDrive/sdm_cifar100/convnext_reliability_v1/`. After reconnecting, rerun setup, corruption preparation, SVHN verification, and evaluation with the same paths/settings; complete matching caches are reused and an interrupted split is recomputed.

Useful report files include `metrics.csv`, `per_class.csv`, `risk_coverage.csv`, `matched_coverage.csv`, `corruption_accuracy.csv`, `ood_metrics.csv`, `calibration_metrics.csv`, and `summary_by_seed.csv`. Check `manifest.json` for checkpoint hashes and protocol details.

A calibration target is an empirical selection rule, not a 95% accuracy guarantee. Clean test and shifted test results are for final reporting only and do not tune thresholds. The pretrained weights may have encountered CIFAR/SVHN-like images; this benchmark cannot verify absence of pretraining overlap. Do not present this result as broad OOD safety or as an SDM result.

## Local checks

`python -m unittest tests.test_convnext_reliability -v` tests score direction/shape, calibration split disjointness, cache writes, and selective-report calculations without downloading data or model weights. Full extraction and inference need the Colab PyTorch/timm GPU environment.
