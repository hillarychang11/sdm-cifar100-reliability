# SDM CIFAR-100 reliability

**Reliability evaluation:** [ResNet Phase 2 notebook](phase2_shift_colab.ipynb) evaluates the scratch-trained ResNet checkpoints. [ConvNeXt reliability notebook](convnext_reliability_colab.ipynb) evaluates the completed ImageNet-22k ConvNeXt checkpoints without retraining, including feature extraction, calibration, selective prediction, CIFAR-100-C, and SVHN. See the [ConvNeXt run guide](docs/convnext_reliability_run_guide.md). These are baseline methods; they do not implement SDM.

**Next experiment:** [Phase 3 hierarchy notebook](phase3_hierarchy_colab.ipynb) and [run guide](docs/phase3_run_guide.md) use CIFAR-100's official coarse classes to compare flat and coarse-to-fine linear heads on frozen Phase 1 features. It reports class-level false positives/false negatives and recall. It does not retrain ResNet or claim the hierarchy improves accuracy until the Colab run produces results.

**Accuracy architecture experiment:** [ConvNeXt-Base fine-tuning notebook](convnext_base_cifar100_colab.ipynb) and [run guide](docs/convnext_accuracy_run_guide.md) record the team's ImageNet-22k-pretrained ConvNeXt hint with a lower backbone learning rate. Across two seeds it reached 93.36% and 93.57% clean CIFAR-100 test accuracy (93.47% mean, 0.15 percentage-point sample standard deviation). This is an empirical accuracy comparison; it does not identify whether pretraining or architecture caused the gain.

## Phase 1 foundation

Open **[phase1_colab.ipynb](phase1_colab.ipynb)** in Google Colab by uploading it, select a GPU runtime, and run the cells in order. The notebook is self-contained; it writes its bundled pipeline code into the runtime and saves experiment artifacts to Google Drive. No GitHub checkout is required.

It covers dataset downloads, EDA and exported figures, ResNet-18 training for seeds 0 and 1, resumable checkpoints, deterministic feature/logit extraction, artifact validation, and mean ± sample standard deviation of classification accuracy. The default is 100 epochs per seed. A one-epoch smoke mode uses a separate output folder. An executed notebook with initial two-seed results is saved in `results/phase1_executed.ipynb`; see the result notes below.

## Experimental design

- Fixed stratified split: 40,000 training, 5,000 validation, 5,000 calibration; the official 10,000 test images remain separate.
- Validation selects the best checkpoint. Calibration never selects backbone checkpoints.
- Seeds 0 and 1 share split membership but vary training randomness.
- Extraction uses evaluation transforms, stable original IDs, and every sample (including partial batches).
- Clean test, three corruption types × five severities, and all 26,032 SVHN test images are extracted. SVHN labels are provenance only, never CIFAR accuracy targets.
- Accuracy targets are research goals, not guarantees. Phase 1 does not implement an abstention guarantee.

## Files retained

| File | Purpose |
| --- | --- |
| `phase1_colab.ipynb` | Complete Colab workflow and EDA |
| `data.py` | Datasets, stratified split IDs, deterministic loaders |
| `prepare_data.py` | Official corruption archive download, checksum verification, selective extraction |
| `model.py` | CIFAR-adapted ResNet-18 |
| `train.py` | Training, validation selection, epoch-boundary resume |
| `extract_features.py` | Complete per-seed feature/logit arrays and completion manifests |
| `scripts/build_notebook.py` | Rebuild the self-contained notebook after changing modules |
| `tests/test_phase1.py` | Synthetic pipeline tests without dataset downloads |

The modules remain useful for CLI execution and testing; they are not unused duplicates. The notebook bundles them so it can run before repository changes are published. Regenerate it with `python scripts/build_notebook.py` after editing source.

## Historical Phase 1 cleanup review

During the Phase 1 cleanup, removed `baselines.py`, `sdm.py`, `train_sdm_adaptor.py`, `evaluate.py`, and `run_evaluation.py` from this Phase 1 deliverable. They implement future Phase 2 functionality and are not dependencies of the foundation workflow. Their previous versions remain in Git history. This removal does not mean reliability evaluation is unnecessary for the overall project.

The old Phase 2 implementation also needs correction before reuse: training references were used to build purported calibration CDFs, nearest-neighbor queries included their own training exemplars, AUROC did not average tied ranks, and empirical calibration accuracy was described as a guarantee. These findings are from code inspection, not a verified reproduction of the SDM paper. The old distance baseline was k-nearest-neighbor distance, not centroid distance or logit energy.

Foundation fixes include checkpoint-directory creation, complete history/RNG persistence, separate validation/calibration data, deterministic extraction with no dropped tail, original sample IDs, separate seed directories, and a top-level corruption Dataset compatible with worker spawning.

## Local usage

Install a compatible PyTorch/torchvision pair for your platform plus `numpy scipy pandas matplotlib`. The notebook uses Colab's provided PyTorch/torchvision installation and records the installed environment.

```bash
python data.py
python -c 'from prepare_data import download_corruptions; download_corruptions()'
python train.py --epochs 100 --seed 0
python extract_features.py --checkpoint runs/seed0/best.pt
python train.py --epochs 100 --seed 1
python extract_features.py --checkpoint runs/seed1/best.pt
python -m unittest discover -s tests -v
```

`runs/seedN/outputs/` contains `{split}_{logits,features,labels,ids}.npy` and `manifest.json`. Logits have 100 columns and features 512. A manifest exists only after all requested splits finish. Interrupted extraction is rerun in full. Retain the checkpoint, split IDs, and manifest with the arrays.

The [official CIFAR-100-C archive](https://zenodo.org/records/3555552) is about 2.9 GB. The notebook extracts the requested three corruption arrays; allow roughly 10 GB of temporary disk space and several GB of Drive space. Runtime datasets are ephemeral; Drive checkpoints and outputs persist. Reproducibility requires a consistent software/hardware environment; see [PyTorch guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html).

## Verification performed

Five synthetic tests pass: balanced/disjoint splits, corruption severity indexing and label layouts, model output shapes, complete deterministic extraction with OOD semantics, and exact CPU checkpoint-resume equivalence to an uninterrupted run. Notebook schema, code-cell syntax, bundled-source parity, and Git whitespace checks also pass. Full dataset downloads, Drive integration, and the two 100-epoch GPU experiments have not been executed locally; run the notebook in Colab for those checks and results.

## Team updates — October 4, 2026

See the [team integration review](docs/team_review_2026-10-04.md) for the pulled notebook results, methodological issues, and proposed next tasks. Teammates have since added a new `baselines.py`, `temperature_scaling.py`, and `metrics.py`, and Ethan’s notebook includes SDM class-subset experiments. The historical cleanup section does not describe the current availability of those new baseline modules.

## Initial Phase 1 results

[Executed Colab notebook](results/phase1_executed.ipynb) preserves the downloaded run outputs. Its training plot shows both seeds through 100 epochs, and the final cell reports successful artifact checks. Clean test accuracy is **75.34% ± 0.20 percentage points** (mean ± sample standard deviation across two seeds).

| Corruption | Severity 1 accuracy | Severity 5 accuracy |
| --- | ---: | ---: |
| Gaussian noise | 43.93% | 10.16% |
| Motion blur | 65.88% | 41.61% |
| JPEG compression | 61.08% | 43.72% |

These results show accuracy degradation under shift; they do not yet establish overconfidence, SDM performance, or a selective-accuracy guarantee. The executed notebook retains a Drive-mount error in an earlier cell and lacks some EDA outputs, despite later successful result outputs. It is a saved session snapshot, not a clean top-to-bottom execution record. Checkpoints and arrays remain in the author's Google Drive and are not included or independently verified here. Use the root `phase1_colab.ipynb` for a fresh run.
