# Per-class SDM acceptance and calibration findings

This analysis addresses the request to compare acceptance rates for individual classes at fixed alpha requirements. It uses the saved failed/successful five-class models in `calibration_pair.zip`. The plots reproduce existing model outputs; no model fitting, inference, or threshold tuning was performed.

## Experimental setting

| Configuration | Original CIFAR-100 class IDs | Overall test accuracy | Fitted region alphas |
|---|---|---:|---|
| A: includes bowl | 10, 12, 16, 17, 31 | 97.6% | None |
| B: replaces bowl with otter | 12, 16, 17, 31, 55 | 99.4% | 0.65, 0.75, 0.85, 0.95 |

Each model has 500 test images, with 100 per class. These are one exported model per configuration, not ten-seed means. The SDK's centroid-region results are used throughout. Replacing a class changes the task and fitted model, so this pair does not isolate a causal effect of removing bowl.

## Acceptance varies substantially by class

At alpha >= 0.95, configuration B admits:

| True class | Accepted / test images | Acceptance rate |
|---|---:|---:|
| Bridge (12) | 39 / 100 | 39% |
| Can (16) | 21 / 100 | 21% |
| Castle (17) | 40 / 100 | 40% |
| Elephant (31) | 81 / 100 | 81% |
| Otter (55) | 43 / 100 | 43% |
| Overall | 224 / 500 | 44.8% |

All 224 admitted predictions are correct in this saved test result. This is observed accepted accuracy, not a guarantee for future inputs. Configuration A admits no examples because it has no fitted positive-alpha regions; its accepted accuracy is undefined, while overall classification accuracy remains 97.6%.

The gap between 21% and 81% acceptance shows that a single overall coverage value can hide substantial differences between classes. Acceptance rates alone do not establish differences in class-level accepted accuracy.

![Per-class test acceptance at four alpha requirements](../results/per_class_review/per_class_acceptance.png)

The chart includes all four fitted levels of the successful configuration. Each class's denominator is its complete set of test images, rather than the number of images predicted as that class. A requested alpha uses the least strict SDK-reported cumulative region at or above that requirement. No qualifying region yields zero acceptance.

## High classification accuracy can coexist with weak probability evidence

In configuration A, bowl is correctly classified on 48 of 50 calibration images (96%). There are 48 eligible calibration rows for this class, but the largest true-class SDM probability among them is only 0.496508. None reaches even the lowest alpha in the default 0.05 grid, 0.55. This supports the class-specific bottleneck explanation: a class can have accurate point predictions while lacking the probability evidence required for region construction.

The failed model's other classes have many high-probability rows, showing why pooling all classes can obscure this issue. The second chart therefore separates each class's eligible calibration probabilities and annotates point-prediction accuracy on all 50 calibration examples. Eligibility follows the saved model's `floor(qPrime) > oodLimit` condition. The plot does not show test acceptance rates or a direct improvement experiment.

![Per-class calibration probability evidence](../results/per_class_review/per_class_calibration_evidence.png)

## Hypothesis and next test

A shared similarity cutoff may be restrictive when class-specific probability and similarity distributions differ. A useful next experiment would compare the existing region procedure with a prespecified class-specific similarity-cutoff variant, holding the model, class set, and data splits fixed. SDM already has class-specific output-probability thresholds; this hypothesis concerns the shared similarity cutoff. Any modified method needs independent calibration and held-out evaluation of coverage, accepted errors, and class-level outcomes. These plots do not establish that the modification improves performance or retains the original calibration interpretation.

## Reproduction

From the repository root, with matplotlib installed:

```bash
python scripts/plot_per_class_calibration.py --archive calibration_pair.zip --out results/per_class_review
```

Alternatively, open [the self-contained review notebook](../per_class_calibration_review_colab.ipynb) in Google Colab, upload the committed `calibration_pair.zip`, and run its cells in order. No GPU is required. The notebook embeds the plotting code so it does not require GitHub authentication.

The machine-readable values are saved in [per_class_summary.json](../results/per_class_review/per_class_summary.json). The source ZIP's SHA-256 is `3dea5300f357794792a691d845df67d54c2f4ba84945f043505533a2b28edef5` and was read from repository commit `5a44d1f`. Inputs are each configuration's `class_mapping.json`, `test_report.json`, `calibration_rows.jsonl`, and model manifest. Model weights are not loaded.
