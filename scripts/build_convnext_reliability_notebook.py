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

add('markdown', """## Setup, authenticate, and check saved model files

Mount the Drive that contains the completed ConvNeXt run. The repository is private, so add a GitHub fine-grained token as a Colab Secret named `GH_TOKEN` with **Contents: Read-only** access to this repository, then enable notebook access to that secret. Do not paste the token into a notebook cell. The token is passed to Git through a temporary process environment and is not written to Drive.

Each evaluated seed must have `best.pt`, `split_indices.npz`, `outputs/manifest.json`, and the saved calibration/test logits, labels, and IDs. The notebook evaluates every requested seed with complete artifacts. If seed 1 is incomplete, it warns and evaluates seed 0 only so you can get a clearly labeled preliminary result; it never substitutes the ResNet manifest or starts training. Rerun this setup after seed 1's training notebook has finished exporting its files to include both seeds.""")

add('code', """import base64, os, shutil, subprocess, sys
from pathlib import Path
from google.colab import drive, userdata

drive.mount('/content/drive')
REPO = Path('/content/sdm-cifar100-reliability')
repo_url = 'https://github.com/hillarychang11/sdm-cifar100-reliability.git'
try:
    token = userdata.get('GH_TOKEN')
except Exception as exc:
    raise RuntimeError('Add a Colab Secret named GH_TOKEN and grant this notebook access.') from exc
if not token:
    raise RuntimeError('The GH_TOKEN Colab Secret is empty or unavailable.')

env = os.environ.copy()
env['GIT_CONFIG_COUNT'] = '1'
env['GIT_CONFIG_KEY_0'] = 'http.https://github.com/.extraheader'
env['GIT_CONFIG_VALUE_0'] = 'AUTHORIZATION: basic ' + base64.b64encode(
    f'x-access-token:{token}'.encode()).decode()
del token
if REPO.exists() and not (REPO / '.git').exists():
    shutil.rmtree(REPO)  # temporary Colab runtime files only
if (REPO / '.git').exists():
    subprocess.run(['git', '-C', str(REPO), 'pull', '--ff-only'], check=True, env=env)
else:
    subprocess.run(['git', 'clone', '--depth', '1', repo_url, str(REPO)], check=True, env=env)
del env
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

DATA_ROOT = Path('/content/data')
RUN_ROOT = Path('/content/drive/MyDrive/sdm_cifar100/convnext_base_in22k')
REPORT_ROOT = Path('/content/drive/MyDrive/sdm_cifar100/convnext_reliability_v1')
SEEDS = [0, 1]
CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'jpeg_compression']
BATCH_SIZE = 32
WORKERS = 2

required = ('best.pt', 'split_indices.npz', 'outputs/manifest.json',
            'outputs/cal_logits.npy', 'outputs/cal_labels.npy', 'outputs/cal_ids.npy',
            'outputs/test_clean_logits.npy', 'outputs/test_clean_labels.npy',
            'outputs/test_clean_ids.npy')
available, incomplete = [], {}
for seed in SEEDS:
    missing = [name for name in required if not (RUN_ROOT / f'seed{seed}' / name).is_file()]
    if missing:
        incomplete[seed] = missing
    else:
        available.append(seed)
if not available:
    details = '\\n'.join(f'seed{s}: {", ".join(files)}' for s, files in incomplete.items())
    raise FileNotFoundError('No complete ConvNeXt seed artifacts found under RUN_ROOT:\\n' + details)
SEEDS = available
if incomplete:
    print('WARNING: incomplete seed artifacts will be skipped for this preliminary run:')
    for seed, files in incomplete.items():
        print(f'  seed {seed}: missing {", ".join(files)}')
    print('This run is single-seed and must not be reported as a two-seed result.')
print('Seeds selected for evaluation:', SEEDS)
print('Run artifacts:', RUN_ROOT)
print('Corruption data:', DATA_ROOT)
print('Reports:', REPORT_ROOT)""")

add('markdown', """## Download the requested corruption arrays

The official archive is about 2.9 GB. This extracts only the three requested corruption arrays and their labels. The downloader resumes a partial archive download when the runtime remains available. If Colab resets, its `/content` disk may be cleared and the archive may need to download again.""")

add('code', """from prepare_shift_data import prepare
prepare(DATA_ROOT, CORRUPTIONS)""")

add('markdown', """## Ensure the SVHN test file is available

The evaluator needs the SVHN test split for far-OOD metrics. If the default Stanford download fails, this cell fetches the same file from a Hugging Face dataset mirror and verifies it with torchvision's expected MD5 before evaluation.""")

add('code', """from pathlib import Path
from shutil import copyfile
from torchvision.datasets import SVHN
from torchvision.datasets.utils import check_integrity

DATA_ROOT = Path(DATA_ROOT)
DATA_ROOT.mkdir(parents=True, exist_ok=True)
_, filename, md5 = SVHN.split_list["test"]
path = DATA_ROOT / filename

if not check_integrity(str(path), md5):
    from huggingface_hub import hf_hub_download
    cached = hf_hub_download(
        repo_id="darcook/DCPV-Artifacts",
        repo_type="dataset",
        filename="data/svhn/test_32x32.mat",
    )
    copyfile(cached, path)

if not check_integrity(str(path), md5):
    raise ValueError("SVHN test file is missing or failed its MD5 check.")
print("Verified SVHN test file:", path)""")

add('markdown', """## Extract and evaluate

Select a GPU runtime. This uses the completed ConvNeXt checkpoints and does not train. The batch size (32) and mixed-precision inference match the training notebook's saved calibration/test logits. Complete matching feature and shifted-score caches are reused; partial or stale caches are recomputed.

If Colab disconnects, rerun setup, CIFAR-100-C preparation, SVHN verification, and evaluation. The clean test labels are used only for final metrics. SVHN labels are used only to validate loading; digit labels are not treated as CIFAR-100 classes.""")

add('code', """import torch
from convnext_reliability import run
assert torch.cuda.is_available(), 'Select a GPU runtime before evaluation.'
results = run(run_root=RUN_ROOT, data_root=DATA_ROOT, report_root=REPORT_ROOT,
              seeds=SEEDS, corruptions=CORRUPTIONS, batch_size=BATCH_SIZE,
              workers=WORKERS, use_amp=True)
print('Completed seeds:', results['seeds'])""")

add('code', """import pandas as pd
import matplotlib.pyplot as plt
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
corruption_accuracy = pd.read_csv(REPORT_ROOT/'corruption_accuracy.csv')
display(corruption_accuracy.sort_values(['corruption', 'severity', 'seed']))
fig, ax = plt.subplots(figsize=(9, 5))
for corruption, group in corruption_accuracy.groupby('corruption'):
    summary = group.groupby('severity').accuracy.agg(['mean', 'std']).reset_index()
    ax.plot(summary.severity, summary['mean'], marker='o', label=corruption)
ax.set(xlabel='CIFAR-100-C severity', ylabel='Top-1 accuracy',
       title='ConvNeXt accuracy as corruption severity increases', xticks=[1, 2, 3, 4, 5])
ax.set_ylim(0, 1); ax.grid(alpha=.25); ax.legend()
fig.tight_layout(); fig.savefig(REPORT_ROOT/'corruption_accuracy_by_severity.png', dpi=160); plt.show()

print('Accepted accuracy and coverage by corruption severity (calibration-fitted thresholds)')
shift_metrics = metrics[metrics.split.str.startswith('test_c_')].copy()
shift_metrics['corruption'] = shift_metrics['split'].str.extract(r'test_c_(.*)_sev[1-5]')[0]
shift_metrics['severity'] = shift_metrics['split'].str.extract(r'_sev([1-5])').astype(int)
display(shift_metrics.sort_values(['corruption', 'severity', 'method', 'target']))
target_metrics = shift_metrics[(shift_metrics.target == 0.90) &
                               (shift_metrics.method != 'all_predictions')]
target_plot = (target_metrics.groupby(['corruption', 'severity', 'method'], as_index=False)
               [['coverage', 'accepted_accuracy']].mean())
fig, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(16, 4.5), sharey=True)
for ax, corruption in zip(axes, CORRUPTIONS):
    subset = target_plot[target_plot.corruption == corruption]
    for method, group in subset.groupby('method'):
        group = group.sort_values('severity')
        ax.plot(group.severity, group.coverage, marker='o', label=f'{method} coverage')
        ax.plot(group.severity, group.accepted_accuracy, marker='x', linestyle='--',
                label=f'{method} accepted accuracy')
    ax.set_title(corruption); ax.set_xlabel('Severity'); ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(alpha=.25)
axes[0].set_ylabel('Rate')
axes[-1].legend(bbox_to_anchor=(1.04, 1), loc='upper left', fontsize=8)
fig.suptitle('Frozen 90% calibration-target policies under corruption')
fig.tight_layout(); fig.savefig(REPORT_ROOT/'corruption_selective_by_severity.png', dpi=160); plt.show()

print('SVHN OOD detection and frozen-policy rejection')
ood = pd.read_csv(REPORT_ROOT/'ood_metrics.csv')
display(ood)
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
(ROOT / 'notebooks' / 'convnext_reliability_colab.ipynb').write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
print('Wrote convnext_reliability_colab.ipynb')
