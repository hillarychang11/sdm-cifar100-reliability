"""Regenerate the self-contained Colab notebook from the repository modules."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []
def add(kind, text):
    cell = dict(cell_type=kind, metadata={}, source=text.strip()+'\n')
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)
def md(text): add('markdown', text)
def code(text): add('code', text)

md('# CIFAR-100 ResNet-18 baseline')
code('''%pip -q install numpy scipy pandas matplotlib
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import sys, json, platform, subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torchvision
print('Python:', platform.python_version(), 'torch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU selected')''')
md('## Configuration')
code('''from google.colab import drive
drive.mount('/content/drive')
SMOKE_TEST = False
SEEDS = [0, 1]
EPOCHS = 1 if SMOKE_TEST else 100
SPLIT_SEED = 42
BATCH_SIZE = 128
WORKERS = 2
CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'jpeg_compression']
EXPERIMENT = 'phase1_smoke' if SMOKE_TEST else 'phase1_full'
DATA_ROOT = Path('/content/sdm_data')
RUN_ROOT = Path('/content/drive/MyDrive/sdm_cifar100') / EXPERIMENT
FIGURES = RUN_ROOT / 'eda'
FIGURES.mkdir(parents=True, exist_ok=True)
SOURCE = Path('/content/sdm_phase1_source')
SOURCE.mkdir(exist_ok=True)
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
(RUN_ROOT / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
(RUN_ROOT / 'runtime.json').write_text(json.dumps(dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), indent=2))
print('Results:', RUN_ROOT)''')
md('## Source')
modules = {name: (ROOT / 'src' / name).read_text() for name in ['data.py','model.py','train.py','extract_features.py','prepare_data.py']}
code('MODULES = '+repr(modules)+'''\nfor name, source in MODULES.items():
    (SOURCE / name).write_text(source)
# Preserve the exact source used for this experiment.
import hashlib
source_hash = hashlib.sha256(json.dumps(MODULES, sort_keys=True).encode()).hexdigest()
record = RUN_ROOT / 'source_sha256.txt'
if record.exists() and record.read_text() != source_hash:
    raise RuntimeError('Source changed. Choose a new EXPERIMENT name before continuing.')
record.write_text(source_hash)
for name, source in MODULES.items():
    (RUN_ROOT / name).write_text(source)
print('Pipeline ready:', list(MODULES))''')
md('## Datasets')
code('''from data import cifar_datasets, svhn_dataset, CIFAR100C
from prepare_data import download_corruptions
splits, indices = cifar_datasets(str(DATA_ROOT), SPLIT_SEED)
svhn = svhn_dataset(str(DATA_ROOT))
download_corruptions(DATA_ROOT, CORRUPTIONS)
assert len(np.unique(np.concatenate(list(indices.values())))) == 50000
for a, b in [('train', 'val'), ('train', 'cal'), ('val', 'cal')]:
    assert not np.intersect1d(indices[a], indices[b]).size
for corruption in CORRUPTIONS:
    for severity in range(1, 6):
        ds = CIFAR100C(DATA_ROOT, corruption, severity)
        assert np.array_equal(ds.labels, splits['test_clean'].targets)
summary = pd.DataFrame([dict(split=k, images=len(v), shape=str(tuple(v[0][0].shape))) for k,v in splits.items()] + [dict(split='SVHN test (OOD)', images=len(svhn), shape=str(tuple(svhn[0][0].shape)))])
summary.to_csv(FIGURES / 'dataset_summary.csv', index=False)
display(summary)''')
md('## Class balance and examples')
code('''clean_train = splits['train'].dataset
classes = clean_train.classes
counts = pd.DataFrame({name: np.bincount(np.asarray(clean_train.targets)[idx], minlength=100) for name, idx in indices.items()}, index=classes)
counts.to_csv(FIGURES / 'class_counts.csv')
ax = counts.plot(figsize=(16,4), title='Class counts by development split')
ax.set(xlabel='CIFAR-100 class', ylabel='Images')
plt.tight_layout(); plt.savefig(FIGURES / 'class_balance.png', dpi=160); plt.show()
display(counts.describe())
fig, axes = plt.subplots(2, 8, figsize=(14,4))
for ax, idx in zip(axes.flat, indices['train'][::len(indices['train'])//16][:16]):
    ax.imshow(clean_train.data[idx]); ax.set_title(classes[clean_train.targets[idx]], fontsize=9); ax.axis('off')
fig.suptitle('CIFAR-100 training examples'); fig.tight_layout()
fig.savefig(FIGURES / 'clean_examples.png', dpi=160); plt.show()''')
md('## Corruption examples')
code('''example_id = 0
clean_test = splits['test_clean']
fig, axes = plt.subplots(len(CORRUPTIONS), 6, figsize=(13, 2.5*len(CORRUPTIONS)), squeeze=False)
changes = []
for row, corruption in enumerate(CORRUPTIONS):
    axes[row,0].imshow(clean_test.data[example_id]); axes[row,0].set_title('Clean')
    for severity in range(1,6):
        ds = CIFAR100C(DATA_ROOT, corruption, severity)
        axes[row,severity].imshow(ds.images[ds.start+example_id]); axes[row,severity].set_title(f'Severity {severity}')
        # Fixed first 1,000 paired images for descriptive EDA, in chunks to limit memory.
        total = 0.
        for start in range(0,1000,100):
            altered = ds.images[ds.start+start:ds.start+start+100].astype(np.float32)
            original = clean_test.data[start:start+100].astype(np.float32)
            total += np.abs(altered-original).sum()
        changes.append(dict(corruption=corruption, severity=severity, mean_absolute_pixel_change=total/(1000*32*32*3)))
    axes[row,0].set_ylabel(corruption)
    for ax in axes[row]:
        ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(f'Paired test image {example_id}: {classes[clean_test.targets[example_id]]}')
fig.tight_layout(); fig.savefig(FIGURES / 'corruption_grid.png', dpi=160); plt.show()
changes = pd.DataFrame(changes)
changes.to_csv(FIGURES / 'corruption_pixel_change.csv', index=False)
changes.pivot(index='severity', columns='corruption', values='mean_absolute_pixel_change').plot(marker='o', ylabel='Mean absolute pixel change (0–255)', title='Descriptive pixel change on 1,000 paired images')
plt.tight_layout(); plt.savefig(FIGURES / 'corruption_pixel_change.png', dpi=160); plt.show()''')
md('## SVHN examples')
code('''fig, axes = plt.subplots(2,8,figsize=(14,4))
for i, ax in enumerate(axes.flat):
    ax.imshow(svhn.data[i].transpose(1,2,0)); ax.set_title(f'Digit {svhn.labels[i]}'); ax.axis('off')
fig.suptitle('SVHN test examples (OOD)'); fig.tight_layout()
fig.savefig(FIGURES / 'svhn_examples.png', dpi=160); plt.show()
plt.bar(range(10), np.bincount(svhn.labels, minlength=10))
plt.xticks(range(10)); plt.xlabel('Digit'); plt.ylabel('Images'); plt.title('SVHN test label counts')
plt.tight_layout(); plt.savefig(FIGURES / 'svhn_counts.png', dpi=160); plt.show()''')
md('## Training')
code('''assert torch.cuda.is_available(), 'Select a GPU runtime before training.'
# Run scripts in fresh processes so DataLoader workers and resumed RNG state are isolated.
for seed in SEEDS:
    subprocess.run([sys.executable, '-u', str(SOURCE / 'train.py'),
                    '--root', str(DATA_ROOT), '--run_dir', str(RUN_ROOT),
                    '--seed', str(seed), '--split_seed', str(SPLIT_SEED), '--epochs', str(EPOCHS),
                    '--batch_size', str(BATCH_SIZE), '--workers', str(WORKERS)], check=True)''')
code('''fig, axes = plt.subplots(1,2,figsize=(12,4))
for seed in SEEDS:
    history = pd.read_json(RUN_ROOT / f'seed{seed}' / 'history.json')
    for metric, ax in zip(['loss', 'accuracy'], axes):
        for split in ['train', 'val']:
            ax.plot(history.epoch, history[f'{split}_{metric}'], label=f'{split}, seed {seed}')
        ax.set(xlabel='Epoch', ylabel=metric); ax.legend()
fig.tight_layout(); fig.savefig(FIGURES / 'training_curves.png', dpi=160); plt.show()''')
md('## Feature extraction')
code('''for seed in SEEDS:
    subprocess.run([sys.executable, '-u', str(SOURCE / 'extract_features.py'),
                    '--checkpoint', str(RUN_ROOT / f'seed{seed}' / 'best.pt'),
                    '--root', str(DATA_ROOT), '--workers', str(WORKERS),
                    '--corruptions', *CORRUPTIONS], check=True)''')
md('## Results')
code('''rows = []
expected = {'train':40000, 'val':5000, 'cal':5000, 'test_clean':10000, 'test_svhn':26032}
expected.update({f'test_c_{c}_sev{s}':10000 for c in CORRUPTIONS for s in range(1,6)})
for seed in SEEDS:
    out = RUN_ROOT / f'seed{seed}' / 'outputs'
    manifest = json.loads((out / 'manifest.json').read_text())
    assert set(manifest['splits']) == set(expected)
    for name, n in expected.items():
        for key, shape in [('logits',(n,100)), ('features',(n,512)), ('labels',(n,)), ('ids',(n,))]:
            arr = np.load(out / f'{name}_{key}.npy', mmap_mode='r')
            assert arr.shape == shape and np.isfinite(arr).all(), (seed,name,key)
        ids = np.load(out / f'{name}_ids.npy')
        assert np.array_equal(ids, indices[name] if name in indices else np.arange(n))
        labels = np.load(out / f'{name}_labels.npy')
        expected_labels = np.asarray(clean_train.targets)[indices[name]] if name in indices else (svhn.labels if name == 'test_svhn' else clean_test.targets)
        assert np.array_equal(labels, expected_labels)
        if manifest['splits'][name]['accuracy'] is not None:
            rows.append(dict(seed=seed, split=name, accuracy=manifest['splits'][name]['accuracy']))
report = pd.DataFrame(rows)
report.to_csv(RUN_ROOT / 'accuracy_by_seed.csv', index=False)
summary = report.groupby('split').accuracy.agg(['mean','std'])
summary.to_csv(RUN_ROOT / 'accuracy_summary.csv')
display(summary.style.format('{:.4f}'))
print('All expected artifacts verified. Output root:', RUN_ROOT)
print('SMOKE TEST ONLY — not final benchmark results.' if SMOKE_TEST else 'Phase 1 complete for configured seeds.')''')

md('## Accuracy by severity')

code('''corruption_rows = report[report['split'].str.startswith('test_c_')].copy()

corruption_rows['severity'] = (
    corruption_rows['split']
    .str.extract(r'_sev(\\d+)$')[0]
    .astype(int)
)

corruption_rows['corruption'] = (
    corruption_rows['split']
    .str.replace('test_c_', '', regex=False)
    .str.replace(r'_sev\\d+$', '', regex=True)
)

corruption_summary = (
    corruption_rows
    .groupby(['corruption', 'severity'])['accuracy']
    .agg(['mean', 'std'])
    .reset_index()
)

clean_mean = report.loc[
    report['split'] == 'test_clean',
    'accuracy'
].mean()

fig, ax = plt.subplots(figsize=(8, 5))

for corruption in CORRUPTIONS:
    subset = corruption_summary[
        corruption_summary['corruption'] == corruption
    ]

    ax.errorbar(
        subset['severity'],
        subset['mean'],
        yerr=subset['std'],
        marker='o',
        capsize=4,
        label=corruption.replace('_', ' ')
    )

ax.axhline(
    clean_mean,
    linestyle='--',
    label=f'clean test mean ({clean_mean:.3f})'
)

ax.set(
    xlabel='Corruption severity',
    ylabel='Classification accuracy',
    title='CIFAR-100 accuracy vs. corruption severity'
)

ax.set_xticks(range(1, 6))
ax.set_ylim(0, 1)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    FIGURES / 'accuracy_vs_corruption_severity.png',
    dpi=160
)
plt.show()

display(
    corruption_summary.style.format({
        'mean': '{:.4f}',
        'std': '{:.4f}'
    })
)
''')
md('## Corruption accuracy')

code('''corruption_table = corruption_summary.copy()

corruption_table['Corruption'] = (
    corruption_table['corruption']
    .str.replace('_', ' ', regex=False)
    .str.title()
)

corruption_table['Severity'] = corruption_table['severity']

corruption_table['Mean accuracy (%)'] = (
    corruption_table['mean'] * 100
)

corruption_table['SD (percentage points)'] = (
    corruption_table['std'] * 100
)

corruption_table = corruption_table[
    [
        'Corruption',
        'Severity',
        'Mean accuracy (%)',
        'SD (percentage points)'
    ]
]

corruption_table.to_csv(
    RUN_ROOT / 'corruption_accuracy_summary.csv',
    index=False
)

display(
    corruption_table.style.format({
        'Mean accuracy (%)': '{:.2f}',
        'SD (percentage points)': '{:.2f}'
    })
)
''')
notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(name='phase1_colab.ipynb', provenance=[]), kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python'), accelerator='GPU'), cells=cells)
for i, cell in enumerate(cells): cell['id'] = f'cell-{i:03d}'
(ROOT / 'notebooks' / 'phase1_colab.ipynb').write_text(json.dumps(notebook, indent=1)+'\n')
print(f'Wrote {len(cells)} cells')
