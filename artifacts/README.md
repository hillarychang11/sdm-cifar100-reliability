# SDM result bundles

The current research notebook is [SDM_dataexplore_ethan_final.ipynb](../notebooks/SDM_dataexplore_ethan_final.ipynb). Use Section 15 for the final summary. Earlier outputs remain in the notebook for comparison; Section 14.15 expands the original 18-subset study to 39 configurations.

| Bundle | Contents | Notebook section |
|---|---|---|
| [section_14_15_final.zip](section_14_15_final.zip) | Expanded class-selection study, weakest-class support, per-class admission, and final handoff | 14.15 |
| [calibration_stability_results.zip](calibration_stability_results.zip) | Fixed five-class configurations across ten training seeds, sensitivity checks, and per-class results | 14.13–14.14a |
| [corruption_severity_results.zip](corruption_severity_results.zip) | Native SDM accuracy and coverage across three corruption families and five severities | 14.14b–f |
| [sdm_14_12_10class_seed2028_repo_export.zip](sdm_14_12_10class_seed2028_repo_export.zip) | Aligned ten-class scores, baseline comparisons, frozen policies, and OOD metrics | 14.12 |
| [calibration_pair.zip](calibration_pair.zip) | One failed and one successful five-class model, calibration rows, fitted regions, and distance references | 14.13 |

## Figures for the presentation

Three selected figures are available directly in [results/final_presentation/](../results/final_presentation/) for slide preparation. The original ZIPs contain the remaining figures and supporting tables.

From `section_14_15_final.zip`:

- [class_selection_variability.png](../results/final_presentation/class_selection_variability.png): high-alpha admission across class counts and selected class sets.
- `scaling_support_vs_accuracy.png`: classification performance and selective admission as the task grows.
- `weakest_class_support_scaling.png`: remaining calibration support for the least-supported class.
- `per_class_alpha_heatmap.png` or `per_class_alpha_grouped_bars.png`: admission for individual classes at different alpha requirements.

Use [severity_tradeoff_presentation.png](../results/final_presentation/severity_tradeoff_presentation.png) for the corruption summary and [calibration_stability_10seeds.png](../results/final_presentation/calibration_stability_10seeds.png) for the controlled class-substitution comparison.

## Reading the results

The final randomized study uses ten class-selection seeds each for 3, 5, and 10 classes, and three each for 2, 4, and 25 classes. These differ from the ten training seeds used in the fixed five-class stability experiment. The studies reuse examples and do not represent independent backbone replications.

The original seed-2028 ten-class comparison had no admission at alpha ≥ 0.95. In the expanded study, one of ten ten-class configurations admitted examples at that requirement. Keep these results separate from the independent [two-seed, full-100-class baseline study](../docs/teammate2_shift_ood_results.md).

Section 14.15 of the final notebook was reconstructed from executed cells and shared results; its displayed outputs are historical records. The final notebook was not rerun end to end in a fresh runtime. The ZIPs provide saved results for review and do not include every dataset or checkpoint needed for reproduction.
