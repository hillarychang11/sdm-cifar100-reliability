# SDM for Reliable AI: Evaluating Selective Reliability in Image Classification

Ethan Chen, Hillary Chang, Peter Le  
UC Berkeley, Master of Information and Data Science  
DATASCI W210 Capstone, Fall 2026

[Project Website](https://hillarychang11.github.io/sdm-reliability-site/) | [Final Report](docs/Selective Reliability in Image Classification: Evaluating SDM Against Confidence and Distance Baselines.pdf)

This project evaluates Similarity-Distance-Magnitude (SDM) for selective image classification on clean, corrupted, and out-of-distribution (OOD) inputs. We study when SDM can establish calibrated reliability regions, how class composition affects calibration, and how SDM compares with conventional confidence- and distance-based reliability scores.

## Main findings

- Across 39 randomized CIFAR-100 class configurations, mean classification accuracy declined from 99.07% to 97.45% between three and ten classes. Mean coverage at minimum alpha 0.95 declined from 57.80% to 4.62%.
- Replacing bowl with otter in a five-class task changed the number of runs fitting an alpha-0.95 region from 0/10 to 10/10. The four remaining classes, backbone, and data partitions were held fixed.
- All 31 configurations with positive qualifying calibration support in every class formed at least one region. None of the eight configurations with a zero-support class formed a region. This diagnostic is related to the SDK's construction requirements and is not an independent predictor.
- Under severity-5 Gaussian noise, one ten-class SDM model retained 98.08% accepted accuracy but only 5.2% coverage.
- SDM and conventional reliability scores exhibit different strengths. No method consistently dominates across all evaluated conditions.

## Calibration and class composition

The main SDM study uses frozen 1,024-dimensional ConvNeXt-Base embeddings from a checkpoint fine-tuned on all 100 CIFAR-100 classes. Each selected class contributes 400 training, 50 calibration, and 100 official test images. A separate 50 images per class are reserved for backbone validation. We use `reexpress-sdm==0.4.8`.

The randomized class-selection study holds the SDM training seed fixed at 2026. Selections are nested where applicable. Coverage averages include configurations without a qualifying region.

| Classes | Configurations | Mean test accuracy | Runs fitting alpha ≥ 0.95 | Mean coverage at alpha ≥ 0.95 |
|---:|---:|---:|---:|---:|
| 2 | 3 | 98.50% | 3/3 | 72.17% |
| 3 | 10 | 99.07% | 10/10 | 57.80% |
| 4 | 3 | 98.58% | 2/3 | 33.50% |
| 5 | 10 | 98.76% | 7/10 | 37.72% |
| 10 | 10 | 97.45% | 1/10 | 4.62% |
| 25 | 3 | 95.51% | 0/3 | 0.00% |

![Calibrated coverage across class counts](results/final_presentation/class_selection_variability.png)

The successful ten-class selection (seed 2032) admitted 462 of 1,000 test images at alpha ≥ 0.95 with zero observed errors. This is an observed result, not a guarantee of perfect future accuracy.

In the separate five-class stability experiment, we vary the SDM training seed from 2026 to 2035. Replacing bowl (class 10) with otter (class 55) yields 10/10 runs fitting alpha 0.95, with mean coverage of 44.1%. Removing the strongest target-class calibration example eliminates the fitted region in all six applicable bowl runs without retraining the classifier.

![Calibration stability across ten training seeds](results/final_presentation/calibration_stability_10seeds.png)

## Distribution shift and baseline comparisons

The selected ten-class task (selection seed 2028) uses a separate class configuration from the successful seed-2032 task above. It has 95.2% native SDM clean test accuracy and fitted alpha levels of 0.55, 0.60, and 0.80, but no region at 0.95.

With calibration held fixed on clean data, the severity-5 results at minimum alpha 0.55 are:

| Corruption | Overall accuracy | Coverage | Accepted accuracy |
|---|---:|---:|---:|
| Gaussian noise | 60.2% | 5.2% | 98.08% |
| JPEG compression | 79.4% | 15.3% | 99.35% |
| Motion blur | 74.9% | 23.1% | 97.40% |

![Selective prediction under distribution shift](results/final_presentation/severity_tradeoff_presentation.png)

We compare SDM with maximum softmax probability (MSP), temperature-scaled MSP, negative entropy, and nearest-class-centroid distance. The primary matched-coverage comparison holds ConvNeXt point predictions fixed. Baselines are matched retrospectively to SDM's admission counts on shifted test scores, so this comparison is a ranking diagnostic rather than a deployable threshold policy.

At approximately 64% clean test coverage, SDM and centroid distance both reject all 4,000 sampled OOD images (2,000 SVHN and 2,000 CIFAR-10). Negative entropy achieves the highest AUROC on both OOD samples. These results describe the sampled inputs, not universal OOD rejection.

A separate full-100-class ConvNeXt baseline study evaluates two checkpoints with clean test accuracies of 93.36% and 93.65%. Its results must not be pooled with the selected ten-class SDM comparison.

## Explore the results

| Analysis | Notebook or documentation | Saved results |
|---|---|---|
| Randomized class configurations and weakest-class support | [Final SDM notebook, Section 14.15](notebooks/SDM_dataexplore_ethan_final.ipynb) | [Class-selection results](artifacts/section_14_15_final.zip) |
| Five-class substitution and calibration stability | [Final SDM notebook, Sections 14.13-14.14a](notebooks/SDM_dataexplore_ethan_final.ipynb) | [Stability results](artifacts/calibration_stability_results.zip), [representative calibration models](artifacts/calibration_pair.zip) |
| Corruption severity and native SDM accuracy | [Final SDM notebook, Sections 14.14b-f](notebooks/SDM_dataexplore_ethan_final.ipynb) | [Corruption results](artifacts/corruption_severity_results.zip) |
| Unified ten-class SDM and baseline comparison | [Final SDM notebook, Section 14.12](notebooks/SDM_dataexplore_ethan_final.ipynb) | [Ten-class export](artifacts/sdm_14_12_10class_seed2028_repo_export.zip) |
| Per-class admission | [Per-class findings](docs/per_class_calibration_findings.md), [review notebook](notebooks/per_class_calibration_review_colab.ipynb) | [Figures and summary](results/per_class_review/) |
| Independent full-100-class baseline comparison | [Baseline notebook](notebooks/convnext_reliability_colab.ipynb), [results summary](docs/convnext_corruption_ood_results.md) | [Two-seed CSV exports](results/convnext_reliability_two_seed/) |

The final SDM notebook's Section 15 summarizes the project.

## Interpreting the metrics

- **Overall accuracy:** Fraction of all evaluated predictions that are correct before abstention.
- **Coverage (admission):** Fraction of evaluated inputs accepted.
- **Accepted accuracy:** Fraction of accepted predictions that are correct. It is undefined when no predictions are accepted.
- **Alpha:** Target class- and prediction-conditional reliability level for an SDM calibrated region. Our experiments use the SDK's centroid-region estimator. Alpha is not a coverage target, a raw class probability, or a formal lower confidence bound on future accuracy.
- **Zero support:** In our diagnostics, a class has no eligible calibration examples with true-class SDM probability ≥ 0.51. Eligibility requires a positive floored rescaled similarity score. The diagnostic is distinct from test-time admission.

## Repository and reproduction

```text
notebooks/    Experiment notebooks, including the final SDM notebook
src/          Training, feature extraction, reliability and evaluation code
scripts/      Notebook builders, plotting and analysis utilities
docs/         Experimental summaries and run instructions
results/      Saved CSVs, figures and executed experiment records
artifacts/    Result bundles and selected calibration model artifacts
tests/        Metric and pipeline checks
```

### Review saved results

The ZIP bundles contain CSV tables, figures, and selected score/model exports. They allow inspection of the reported findings without retraining the backbone. The complete collection of raw datasets, checkpoints, and cached feature vectors is not included.

For the class-selection study, start with `FINAL_RESEARCH_HANDOFF.md`, `random_summary.csv`, `minimum_support_outcome_table.csv`, and `final_key_metrics.json` inside `section_14_15_final.zip`. For the unified comparison, the internal README explains the score fields, thresholds, and evaluation protocols.

### Local setup

Use a compatible PyTorch and torchvision pair for your platform.

```bash
git clone https://github.com/hillarychang11/sdm-cifar100-reliability.git
cd sdm-cifar100-reliability
python -m pip install -e ".[models,dev]"
python -m unittest discover -s tests -v
```

For SDM-specific notebook workflows, use the SDK version recorded in the experiment:

```bash
python -m pip install reexpress-sdm==0.4.8
```

The editable installation supplies the repository's baseline and analysis modules. To regenerate the representative per-class plots from the included calibration archive:

```bash
python scripts/plot_per_class_calibration.py --archive artifacts/calibration_pair.zip --out results/per_class_review
```

### Notebook workflows

The notebooks are designed primarily for Google Colab. Training and feature extraction require a suitable GPU and access to the relevant datasets and saved model artifacts. Review the notebook configuration cells and adjust Google Drive paths to your own environment.

- [ConvNeXt training notebook](notebooks/convnext_base_cifar100_colab.ipynb)
- [ConvNeXt baseline evaluation notebook](notebooks/convnext_reliability_colab.ipynb)

The saved ConvNeXt baseline notebook was originally configured to clone a private repository using a `GH_TOKEN` Colab secret. For a public checkout, the authentication setup can be replaced with a normal Git clone or a local checkout. Never place an access token directly in a notebook.

Some notebook outputs were consolidated from earlier completed runs. The final notebook has not been verified by rerunning every cell end to end in a fresh environment.

## Limitations and future work

The SDM experiments reuse a single frozen backbone and shared data partitions. Nested class selections and repeated training seeds are not independent datasets, and only three 25-class configurations were examined. Observed accepted accuracy and OOD rejection do not establish future reliability guarantees.

Our proposed next steps are to investigate class composition and modular calibration, test class-specific similarity cutoffs, and evaluate reliability-aware feature representations. These interventions remain unvalidated. The experiments address image classification rather than directly measuring hallucinations in generative language models.

## References

- Schmaltz, A. (2026). [Similarity-Distance-Magnitude Activations](https://arxiv.org/abs/2509.12760).
- [Reexpress SDM SDK v0.4.8](https://pypi.org/project/reexpress-sdm/0.4.8/).
- Geifman, Y., and El-Yaniv, R. (2017). [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500).
- Liu, Z., et al. (2022). [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545).
- Krizhevsky, A. (2009). [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf).
- Hendrycks, D., and Dietterich, T. (2019). [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261).
- Guo, C., et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
- Hendrycks, D., and Gimpel, K. (2017). [A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks](https://arxiv.org/abs/1610.02136).

## Acknowledgments

We thank our UC Berkeley MIDS capstone instructors and Dr. Allen Schmaltz for their guidance and technical feedback. Generative AI assisted with code development, debugging, and documentation. The authors are responsible for the experimental results and their interpretation.
