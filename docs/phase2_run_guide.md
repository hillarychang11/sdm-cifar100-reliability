# This week's runnable deliverable: corruption and OOD baselines

Open [phase2_shift_colab.ipynb](../notebooks/phase2_shift_colab.ipynb) in Colab. This is a separate notebook from Phase 1 and Ethan's exploratory SDM notebook. It uses the two existing Phase 1 checkpoints and does not train new backbones.

## What to run

1. Select a Colab GPU, then run the setup/configuration cells and mount the same Google Drive account used for Phase 1.
2. Leave `MODE = 'existing'` for the first run. The notebook looks for a unique two-seed Phase 1 layout under common Drive folders. If there is more than one, set `RUN_ROOT` to the folder containing `seed0/` and `seed1/`. Run all cells. This uses the already extracted clean, three-corruption, and SVHN arrays, so there is no new dataset download or inference if all Phase 1 outputs are present.
3. Set `MODE = 'expanded'`, rerun the configuration, preparation, evaluation, and report cells (or run all). It reuses matching score caches and expands to 19 corruption types at five severities and Fashion-MNIST as a second OOD dataset.
4. Review the CSV tables, figures, and `TEAM_SUMMARY.md` in `MyDrive/sdm_cifar100/phase2_baselines_v2` before sharing. No new results are included in the committed notebook.

Downloads and inference show progress. The complete expanded suite processes approximately one million shifted/OOD images per seed; runtime depends on GPU, server speed, and Drive I/O and may span multiple sessions. Completed per-split caches persist in Drive. On interruption, rerun setup and the evaluation cell with unchanged settings. The current incomplete split is regenerated; completed score caches are reused. If Colab deletes the runtime, downloaded datasets may need downloading again. Switching package versions, calibration configuration, or source code requires a new report folder to avoid mixed provenance.

The corruption archive is approximately 2.9 GB, and extracted runtime data require several more GB; allow roughly 10 GB on runtime disk. New Drive artifacts contain compact scores rather than all shifted embeddings. The original Phase 1 artifacts remain untouched. Additional shifted features for an SDM comparison would require a separate extraction pass.

## What this evaluates

- MSP, negative entropy, temperature-scaled MSP, and negative distance to the nearest training-class centroid. Every method keeps the same backbone predictions.
- Temperature fitting and threshold selection use disjoint, class-balanced halves of the existing calibration split. Training features alone define centroids. Test/OOD labels never select thresholds.
- Targets are 90% and 95% empirical accepted accuracy on the threshold-calibration subset, with a minimum of 100 accepted calibration examples. An unattainable target produces a clearly labeled reject-all policy. Thresholds remain frozen across clean, shifted, and OOD data.
- ID metrics: overall/accepted accuracy, accepted correct/error counts, coverage, rejected correct/error counts, micro/macro recall, per-class precision and recall, confusion matrices with rejection columns, and descriptive Wilson intervals.
- Ranked diagnostics: matched coverage at 10/25/50/75/90/100% and discrete AURC (mean prefix risk). Exact ties use expected random ordering; deployable threshold policies keep ties together. This AURC convention differs from the older trapezoidal `metrics.py` function.
- OOD metrics: tie-correct AUROC with ID positive, OOD acceptance at the first ROC point reaching at least 95% ID TPR, and OOD rejection at frozen calibration policies. The test ROC threshold is descriptive, not a deployable calibration threshold.
- Clean-set reliability diagrams and Expected Calibration Error (ECE) for MSP and temperature-scaled MSP. ECE depends on binning and is not a selective-accuracy guarantee.
- Per-seed tables and mean/sample-standard-deviation summaries. Missing accepted accuracy at zero coverage is retained as undefined, with contributing counts; do not silently omit those failures in presentations.

## Dataset scope and limits

The [corruption source](https://github.com/hendrycks/robustness) and [official archive](https://zenodo.org/records/3555552) define CIFAR-100-C. The notebook labels the 15 standard corruption types separately from four extra types: speckle noise, Gaussian blur, spatter, and saturation. Results are raw accuracy and reliability metrics, not normalized mCE.

SVHN remains the original digit OOD benchmark. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) adds clothing images with 10,000 test samples. Images are resized from 28×28 grayscale to 32×32 replicated RGB and normalized with the same CIFAR constants. The official GitHub HTTPS mirror is used with torchvision's resource checksums. Neither dataset's labels are compared with CIFAR predictions. This second dataset adds a different but relatively easy OOD domain; grayscale/resizing differences may aid rejection and should not be interpreted as broad real-world OOD robustness.

Do not describe 95% as guaranteed: the observed test accuracy may miss the calibration target. Do not hide low recall by quoting only accepted accuracy. The notebook does not claim demographic fairness, implement an appeals workflow, route images to reviewers, or handle private user uploads. The final notebook section explains sharing/privacy limitations. SDM is not yet integrated into this evaluator; preserve Ethan's exploratory results and use these baseline outputs to agree on the same models, splits, and acceptance conventions before comparison.

## Files

| File | Purpose |
| --- | --- |
| `phase2_shift_colab.ipynb` | Self-contained Colab setup, evaluation, plots, and team report |
| `src/shift_evaluation.py` | Checkpoint/input checks, calibration policies, cached inference, CSV exports |
| `src/reliability.py` | Threshold, abstention/recall, centroid, risk–coverage and OOD calculations |
| `src/shift_data.py` | Standard/extra corruption lists and explicit Fashion-MNIST preprocessing |
| `src/prepare_shift_data.py` | Progress-visible, resumable corruption download with checksum |
| `scripts/build_shift_notebook.py` | Regenerate notebook after source edits |

CLI example using only existing arrays:

```bash
python src/shift_evaluation.py --run_root /path/to/phase1_full \
  --report_root /path/to/phase2_baselines_v2 --seeds 0 1 \
  --corruptions gaussian_noise motion_blur jpeg_compression
```

For expanded inference, prepare the archive with `prepare_shift_data.prepare` first, pass additional corruption names, and add `--include_fashion`. Required packages: a compatible PyTorch/torchvision pair, NumPy, SciPy, pandas, matplotlib, and tqdm. Colab normally provides PyTorch/torchvision; the notebook installs the remaining packages and records the environment.

## Verification

Synthetic tests cover tied-score thresholds and ROC, rejection-aware recall, undefined accuracy at zero coverage, class centroids, disjoint calibration fitting subsets, cache reuse/provenance rejection, complete partial-batch inference, and existing-to-expanded evaluation without retraining. Downloader tests simulate both range-resume and servers ignoring range requests. Existing team tests are also run.

The notebook's report cells were executed end to end on synthetic two-seed files, including all 15 original corruption/severity combinations, CSV joins, confusion plots, five exported figures, and the text summary. Schema, code-cell syntax, and bundled-source parity are checked. Synthetic outputs are temporary and are not published as research results. Google Drive integration, the full network downloads, and real GPU expanded inference require the user's Colab run.

Run `python -m unittest discover -s tests -v` for the test suite. With `nbformat` also installed, run `python scripts/check_shift_notebook.py` to reproduce the synthetic notebook-report check.
