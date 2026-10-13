# ConvNeXt-Base CIFAR-100 accuracy run

This is an architecture experiment prompted by the team's suggestion to try ConvNeXt-Base with ImageNet-22k initialization and a smaller learning rate on the backbone. It is separate from the existing Phase 1 scratch ResNet-18 baseline and Phase 3 hierarchy-head experiment.

## Method

- Uses `hf-hub:timm/convnext_base.fb_in22k`, documented as ImageNet-22k-pretrained. It is not the `fb_in22k_ft_in1k` checkpoint that has additionally been fine-tuned on ImageNet-1k. See the [timm model card](https://huggingface.co/timm/convnext_base.fb_in22k).
- Reuses the same deterministic CIFAR-100 split function and split seed as Phase 1: 40k train, 5k validation, 5k calibration, and 10k official test images.
- Upscales 32×32 images to 224×224 and uses ImageNet normalization. Training also uses random crop and horizontal flip.
- Fine-tunes all backbone layers with AdamW at `1e-5` and the new 100-class head at `1e-3`, with cosine decay. The default run is 20 epochs, batch size 16, and seeds 0 and 1.
- Selects the best epoch only on validation accuracy. Calibration logits are saved for later temperature fitting; test logits and classwise precision/recall, false-positive/false-negative counts, confusion pairs, and confusion matrix are saved for final reporting.

## Run

1. Open [convnext_base_cifar100_colab.ipynb](../convnext_base_cifar100_colab.ipynb) in Colab and choose a GPU runtime. The initial pretrained checkpoint is large (roughly 440 MB) and the Base model is more memory-intensive than ResNet-18.
2. Run from the top. Checkpoints and reports are written to `MyDrive/sdm_cifar100/convnext_base_in22k`. Each seed resumes from its saved epoch checkpoint when its configuration is unchanged.
3. Review each seed's `outputs/manifest.json`, `test_clean_per_class.csv`, `test_clean_error_pairs.csv`, and `test_clean_confusion.npy`; then review `summary_by_seed.csv` and `summary_mean_std.csv`.

If a GPU runs out of memory, lower `BATCH_SIZE` and choose a fresh output folder for the changed run configuration. Do not delete a partial run until you have decided whether to preserve it.

## Interpretation and limits

There is no promised 90% result; only the completed Colab run gives an observed accuracy. Keep all 100 classes in the primary benchmark. Removing hard classes changes the task and must only be a separately labeled diagnostic. Compare the pretrained result with the saved scratch ResNet result, while noting the different architecture, resolution, pretraining, and training recipe.

The model card identifies ImageNet-22k as the pretraining dataset, but this is not a proof that CIFAR-100, SVHN, or near-duplicate images were absent from pretraining. Record this as a limitation in OOD comparisons. The new run exports calibration and clean-test logits, but not train embeddings, CIFAR-100-C scores, or OOD predictions. The current Phase 2 evaluator loads the ResNet-18 architecture and 512-dimensional features, so it cannot evaluate these ConvNeXt checkpoints without an architecture-aware extraction/evaluation extension.
