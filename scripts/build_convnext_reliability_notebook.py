"""Build the Colab launcher for ConvNeXt reliability baselines."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def add(kind, source):
    cell = {'cell_type': kind, 'metadata': {},
            'source': source.strip('\n').splitlines(keepends=True)}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add('markdown', """# ConvNeXt CIFAR-100 reliability evaluation

This notebook evaluates the completed ImageNet-22k ConvNeXt-Base checkpoints from the clean-accuracy run. It extracts training/calibration/test embeddings and logits, then compares MSP, negative entropy, temperature-scaled MSP, and training-centroid distance. It also evaluates CIFAR-100-C Gaussian noise, motion blur, and JPEG compression at severities 1–5, plus SVHN as far-OOD.

Temperature is fitted on half of the CIFAR-100 calibration set; the other half selects 90% and 95% empirical accepted-accuracy thresholds. Thresholds remain frozen on clean test, corruptions, and SVHN. These are empirical targets, not guaranteed accuracy. This evaluator does not implement SDM and cannot rule out pretraining-data overlap for ImageNet-22k.""")

add('code', """import importlib.util, subprocess, sys
missing = [name for name in ('timm', 'scipy', 'pandas', 'tqdm') if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
print('Evaluation dependencies ready')""")

add('code', """from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import subprocess

REPO = Path('/content/sdm-cifar100-reliability')
if REPO.exists():
    subprocess.run(['git', '-C', str(REPO), 'pull', '--ff-only'], check=True)
else:
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/hillarychang11/sdm-cifar100-reliability.git', str(REPO)], check=True)
import sys
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA_ROOT = Path('/content/sdm_data')
RUN_ROOT = Path('/content/drive/MyDrive/sdm_cifar100/convnext_base_in22k')
REPORT_ROOT = Path('/content/drive/MyDrive/sdm_cifar100/convnext_reliability_v1')
SEEDS = [0, 1]
CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'jpeg_compression']
BATCH_SIZE = 16
WORKERS = 2
print('Run artifacts:', RUN_ROOT)
print('Data:', DATA_ROOT)
print('Reports:', REPORT_ROOT)""")

add('markdown', """## Download the requested corruption arrays

The official archive is about 2.9 GB. This extracts only the three requested corruption arrays and their labels. The downloader resumes a partial archive download when the runtime remains available. If Colab resets, its `/content` disk may be cleared and the archive may need to download again.""")

add('code', """from prepare_shift_data import prepare
prepare(DATA_ROOT, CORRUPTIONS)""")

add('markdown', """## Extract and evaluate

Select a GPU runtime before starting. Completed clean feature splits are cached under each seed’s Drive folder; completed shifted/OOD score splits are cached in `REPORT_ROOT`. If the runtime disconnects, reconnect, rerun setup and data preparation, then rerun evaluation with the same paths and settings. It reuses complete matching caches. A partial split is recomputed.

The clean test labels are used only for final metrics. They are checked against the labels and predictions saved by the accuracy run. SVHN labels are used only to validate dataset loading; no digit label is treated as a CIFAR-100 class.""")

add('code', """import torch
from convnext_reliability import run
assert torch.cuda.is_available(), 'Select a GPU runtime before evaluation.'
results = run(run_root=RUN_ROOT, data_root=DATA_ROOT, report_root=REPORT_ROOT,
              seeds=SEEDS, corruptions=CORRUPTIONS, batch_size=BATCH_SIZE,
              workers=WORKERS)
print('Completed seeds:', list(results['results']))""")

add('code', """import pandas as pd
from IPython.display import display
print('Clean test selective-prediction results')
metrics = pd.read_csv(REPORT_ROOT/'metrics.csv')
display(metrics[metrics.split == 'test_clean'].sort_values(['method', 'target']))
print('Class-level errors at full coverage; low-recall classes first')
per_class = pd.read_csv(REPORT_ROOT/'per_class.csv')
display(per_class[(per_class.split == 'test_clean') & (per_class.method == 'all_predictions')]
        .sort_values('recall').head(20))
print('Matched-coverage risk and discrete AURC')
display(pd.read_csv(REPORT_ROOT/'matched_coverage.csv').query("split == 'test_clean'"))
print('CIFAR-100-C clean accuracy by corruption severity')
display(pd.read_csv(REPORT_ROOT/'corruption_accuracy.csv'))
print('SVHN OOD detection and frozen-policy rejection')
display(pd.read_csv(REPORT_ROOT/'ood_metrics.csv'))
print('All reports saved under:', REPORT_ROOT)""")

notebook = {
    'cells': cells,
    'metadata': {
        'colab': {'name': 'convnext_reliability_colab.ipynb', 'provenance': []},
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    },
    'nbformat': 4,
    'nbformat_minor': 5,
}
(ROOT / 'convnext_reliability_colab.ipynb').write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
print('Wrote convnext_reliability_colab.ipynb')
