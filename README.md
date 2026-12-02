# SDM CIFAR-100 reliability

Capstone experiments on when image classifiers should predict or abstain. We compare SDM with maximum softmax probability, temperature-scaled MSP, negative entropy, and nearest-class-centroid distance on clean CIFAR-100, corrupted images, and OOD inputs.

## Start here

| Work | Notebook | Results / notes |
|---|---|---|
| SDM experiments and calibration diagnostics | [Final SDM notebook](notebooks/SDM_dataexplore_ethan_final.ipynb) | Sections 14.12–14.15 contain the comparisons, calibration diagnostics, and expanded class-selection study; Section 15 summarizes the findings. |
| Two-seed ConvNeXt reliability baselines | [Reliability evaluation](notebooks/convnext_reliability_colab.ipynb) | [Results](docs/teammate2_shift_ood_results.md) and [CSV exports](results/convnext_reliability_two_seed/) |
| Acceptance rates and calibration evidence by class | [Per-class review](notebooks/per_class_calibration_review_colab.ipynb) | [Findings and figures](docs/per_class_calibration_findings.md) |
| Class errors and hierarchy | [Hierarchy experiment](notebooks/phase3_hierarchy_colab.ipynb) | [Findings](results/phase3_findings.md) |

The two-seed full-100-class baseline and the selected ten-class SDM comparison use different checkpoints and tasks. Keep their results separate. Report coverage alongside accepted accuracy; zero admission means accepted accuracy is undefined. Alpha levels, coverage targets, and accepted-accuracy targets have different meanings.

## Repository layout

```text
notebooks/    Colab workflows and the current SDM research notebook
  archive/    Earlier notebook versions
src/          Training, extraction, scoring, and evaluation modules
scripts/      Plotting, result analysis, notebook builders, and checks
docs/         Findings and run guides
results/      Saved tables, figures, and executed experiment records
artifacts/    Exported scores, calibration models, and final analysis bundles
tests/        Synthetic metric and pipeline checks
```

## Run a notebook

Open the relevant file from `notebooks/` in Google Colab. The training and feature-inference workflows need a GPU. The per-class review only reads saved results and works on CPU.

- [ConvNeXt reliability guide](docs/convnext_reliability_run_guide.md)
- [ConvNeXt training and resume guide](docs/convnext_accuracy_run_guide.md)
- [ResNet corruption/OOD guide](docs/phase2_run_guide.md)
- [Hierarchy experiment guide](docs/phase3_run_guide.md)

The ConvNeXt reliability notebook uses the private repository and requires a read-only `GH_TOKEN` Colab secret. It loads pipeline modules from the checkout's `src/` folder. Other pipeline notebooks bundle their source code. The per-class review asks for `calibration_pair.zip`; download it from [artifacts/](artifacts/calibration_pair.zip) before uploading it to Colab.

Saved notebook outputs are retained as experiment records. They are not evidence that every cell has been rerun in a fresh runtime.

## Local setup

Use a compatible PyTorch/torchvision pair for your platform. From the repository root:

```bash
python -m pip install -e ".[models,dev]"
python -m unittest discover -s tests -v
```

The editable install makes the modules in `src/` importable by tests and analysis code. Individual pipeline CLIs also work directly, for example:

```bash
python src/train.py --epochs 100 --seed 0
python src/extract_features.py --checkpoint runs/seed0/best.pt
```

Training and extraction require the corresponding datasets and model artifacts. Large datasets, checkpoints, and feature arrays remain in Drive or local run folders.

## Review the saved exports

The saved exports are listed in the [artifact guide](artifacts/README.md). The final additions are:

- [Calibration stability](artifacts/calibration_stability_results.zip): two five-class configurations across ten training seeds, calibration sensitivity, and per-class admission.
- [Corruption severity](artifacts/corruption_severity_results.zip): native SDM results for three corruption types at severities 1–5.
- [Expanded class-selection study](artifacts/section_14_15_final.zip): 39 randomized configurations, class-level support diagnostics, summary tables, and presentation figures. Start with `FINAL_RESEARCH_HANDOFF.md` inside the ZIP.

Earlier exports remain available:

- [calibration_pair.zip](artifacts/calibration_pair.zip): failed and successful five-class models, calibration probabilities, fitted regions, distance references, and test reports.
- [sdm_14_12_10class_seed2028_repo_export.zip](artifacts/sdm_14_12_10class_seed2028_repo_export.zip): aligned ten-class SDM/baseline scores, policies, metrics, and figures. Its README describes the internal layout.

Generate the per-class plots directly from the calibration archive:

```bash
python scripts/plot_per_class_calibration.py
```

The output goes to `results/per_class_review/`. Additional saved-result analyses are in `scripts/calibration_pair_visualize.py` and `scripts/reliability_frontier_analysis.py`.

## Rebuild pipeline notebooks

Notebook builders read `src/` and write to `notebooks/`. Running a builder replaces its notebook with a fresh copy without executed outputs, so preserve a completed run before rebuilding it.

```bash
python scripts/build_notebook.py
python scripts/build_shift_notebook.py
python scripts/build_convnext_notebook.py
python scripts/build_convnext_reliability_notebook.py
python scripts/build_seed1_resume_notebook.py
python scripts/build_phase3_notebook.py
```

`python scripts/check_shift_notebook.py` runs the ResNet report cells on temporary synthetic inputs. It does not download data, train a backbone, or publish research results.

## Earlier work

[Phase 1](notebooks/phase1_colab.ipynb) establishes the scratch-trained ResNet-18 foundation with a 40k/5k/5k train/validation/calibration split. [Phase 2](notebooks/phase2_shift_colab.ipynb) evaluates its reliability baselines. [ConvNeXt training](notebooks/convnext_base_cifar100_colab.ipynb) and the [seed-1 resume notebook](notebooks/resume_seed1_export_colab.ipynb) supply the later checkpoints. The completed reliability evaluation uses clean accuracies of 93.36% and 93.65% after seed-1 recovery; older accuracy summaries refer to the earlier run.

Ethan's [v6](notebooks/archive/SDM_dataexplore_ethan_v6.ipynb) and [v7](notebooks/archive/SDM_dataexplore_ethan_v7.ipynb) notebooks are archived. Historical methodology notes are in the [October integration review](docs/team_review_2026-10-04.md). Earlier executed runs remain under `results/`.
