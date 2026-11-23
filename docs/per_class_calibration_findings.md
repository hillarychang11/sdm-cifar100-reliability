# Per-class SDM acceptance and calibration findings

## Experimental setting

| Configuration | Original CIFAR-100 class IDs | Overall test accuracy | Fitted region alphas |
|---|---|---:|---|
| A: includes bowl | 10, 12, 16, 17, 31 | 97.6% | None |
| B: replaces bowl with otter | 12, 16, 17, 31, 55 | 99.4% | 0.65, 0.75, 0.85, 0.95 |

Each configuration uses one saved model and 500 test images, with 100 images per class. The results use the SDK's centroid regions. Since the configurations contain different classes and fitted models, this comparison alone cannot show that replacing bowl caused calibration to improve.

## Per-class acceptance

At alpha >= 0.95, configuration B admits:

| True class | Accepted / test images | Acceptance rate |
|---|---:|---:|
| Bridge (12) | 39 / 100 | 39% |
| Can (16) | 21 / 100 | 21% |
| Castle (17) | 40 / 100 | 40% |
| Elephant (31) | 81 / 100 | 81% |
| Otter (55) | 43 / 100 | 43% |
| Overall | 224 / 500 | 44.8% |

Configuration B accepts 224 of 500 test images, and all 224 predictions are correct. This gives 44.8% coverage and 100% observed accepted accuracy on this test set.

Coverage differs considerably by class: SDM accepts 21% of can images and 81% of elephant images. Reporting only the overall rate would miss this difference. The rates describe how often each class is accepted; they do not, by themselves, measure how accurate those accepted predictions are.

Configuration A accepts no images because it has no fitted positive-alpha regions, despite an overall test accuracy of 97.6%. With no accepted predictions, its accepted accuracy is undefined.

![Per-class test acceptance at four alpha requirements](../results/per_class_review/per_class_acceptance.png)

The plot shows all four fitted alpha levels for configuration B. Acceptance is calculated as the number of accepted images divided by the 100 test images belonging to each true class. Higher alpha requirements generally reduce acceptance. These are observed results from the saved models and do not guarantee future accepted accuracy.

## Calibration probabilities

In configuration A, bowl is correctly classified on 48 of 50 calibration images (96%). However, its highest eligible true-class SDM probability is only 0.4965. None of its 48 eligible examples reaches 0.55, the lowest alpha in the model's default grid. This helps explain how the model can classify bowl accurately while failing the conditions needed to construct a reliability region.

![Calibration probabilities by class](../results/per_class_review/per_class_calibration_evidence.png)

Each dot represents an eligible calibration example. The percentages above each class show classification accuracy on all 50 calibration images. Bowl's scores remain below the dashed 0.55 line despite its high classification accuracy.
