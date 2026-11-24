"""Build the self-contained Colab notebook for Phase 3 hierarchy experiments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def add(kind, source):
    cell = {'cell_type': kind, 'metadata': {}, 'source': source.strip('\n').splitlines(keepends=True)}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def md(source):
    add('markdown', source)


def code(source):
    add('code', source)


md('''# Phase 3 — diagnose class errors and test a coarse-to-fine classifier

This notebook uses the **official CIFAR-100 20-superclass / 100-fine-class hierarchy**. It trains two lightweight classifier heads on each Phase 1 ResNet-18's saved 512-dimensional features: a flat 100-way linear head and a 20-way coarse classifier followed by the selected superclass's five-way fine classifier. It compares both with the original Phase 1 ResNet predictions.

The encoder stays frozen. This isolates whether the hierarchy helps on the existing representations and avoids another backbone training run. The training features fit heads, validation features select epochs, and the clean test set is used only for the final comparison. This is a head-level experiment, not a claim that end-to-end hierarchical training improves accuracy or that any method meets the 95% reliability target.''')
md('''## Before running

Use the Phase 1 Drive folder containing `seed0/outputs/` and `seed1/outputs/`, with each seed's `train`, `val`, and `test_clean` feature, label, ID, and logits arrays plus `manifest.json`. The notebook searches common Drive locations for a unique compatible run. If more than one matches, set `RUN_ROOT` explicitly. It does not train ResNet or recreate missing feature arrays.''')
code('''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torchvision

SEEDS = [0, 1]
RUN_ROOT = Path('/content/drive/MyDrive/sdm_cifar100/phase1_full')
OUTPUT_ROOT = RUN_ROOT.parent / 'phase3_hierarchy'
DATA_ROOT = Path('/content/sdm_data')
EPOCHS = 100
BATCH_SIZE = 1024
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
drive_root = Path('/content/drive/MyDrive')

def compatible_run(path):
    for seed in SEEDS:
        folder = path / f'seed{seed}'
        if not (folder/'outputs'/'manifest.json').exists():
            return False
        for split in ('train','val','test_clean'):
            for key in ('features','labels','ids'):
                if not (folder/'outputs'/f'{split}_{key}.npy').exists():
                    return False
        if not (folder/'outputs'/'test_clean_logits.npy').exists():
            return False
    return True

if not compatible_run(RUN_ROOT):
    candidates = {p.parent.parent.parent for pattern in ('*/seed0/outputs/manifest.json', '*/*/seed0/outputs/manifest.json')
                  for p in drive_root.glob(pattern)}
    found = sorted((p for p in candidates if compatible_run(p)), key=str)
    if len(found) == 1:
        RUN_ROOT = found[0]
    elif found:
        raise RuntimeError('Multiple Phase 1 runs found. Set RUN_ROOT explicitly: '+str(found))
    else:
        raise FileNotFoundError('No compatible two-seed Phase 1 feature run found. Inspect Drive folders; do not retrain from this notebook.')
OUTPUT_ROOT = RUN_ROOT.parent / 'phase3_hierarchy'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print('Phase 1 inputs:', RUN_ROOT)
print('Phase 3 outputs:', OUTPUT_ROOT)
print('Device:', DEVICE, '| torch:', torch.__version__, '| torchvision:', torchvision.__version__)''')

source = (ROOT / 'src' / 'phase3_hierarchy.py').read_text()
code('''PHASE3_SOURCE = ''' + repr(source) + '''
phase3_path = Path('/content/phase3_hierarchy.py')
phase3_path.write_text(PHASE3_SOURCE)
if str(phase3_path.parent) not in sys.path:
    sys.path.insert(0, str(phase3_path.parent))
from phase3_hierarchy import run_phase3
print('Phase 3 source SHA-256:', hashlib.sha256(PHASE3_SOURCE.encode()).hexdigest())''')

md('''## Validate saved artifacts and run the controlled head comparison

The script checks that every saved label matches its original CIFAR-100 sample ID. It reads both seeds and reports each seed separately; two seeds are a preliminary variability estimate. It trains only linear heads on frozen features. An optional Phase 2 error table can help interpret errors, but no class groupings are chosen by inspecting test errors: the hierarchy is fixed by CIFAR-100's published taxonomy.''')
code('''summary = run_phase3(RUN_ROOT, OUTPUT_ROOT, data_root=DATA_ROOT,
                     seeds=SEEDS, epochs=EPOCHS, batch_size=BATCH_SIZE, device=DEVICE)
display(summary.style.format(precision=4))
display(pd.read_csv(OUTPUT_ROOT/'summary_by_seed.csv').sort_values(['seed','method']).style.format(precision=4))''')

md('''## Inspect error patterns

For each fine class, false negatives are true examples of that class predicted elsewhere; false positives are other examples predicted as that class. The tables show the most common directed class confusions. Use per-class recall and the full confusion matrix together: a high overall accuracy can hide weak recall for particular classes.''')
code('''all_classes = pd.read_csv(OUTPUT_ROOT/'per_class_all_seeds.csv')
display(all_classes[(all_classes.seed == 0)].sort_values(['method','recall']).groupby('method', sort=False).head(10))
for method in ['phase1_flat_resnet18','flat_linear','coarse_to_fine']:
    pairs = pd.read_csv(OUTPUT_ROOT/'seed0'/f'{method}_error_pairs.csv')
    print(f'Top directed test confusions, seed 0 — {method}')
    display(pairs.head(15))''')
code('''methods = ['phase1_flat_resnet18','flat_linear','coarse_to_fine']
fig, axes = plt.subplots(1, 3, figsize=(21, 6))
for ax, method in zip(axes, methods):
    cm = np.load(OUTPUT_ROOT/'seed0'/f'{method}_confusion.npy')
    row_sum = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
    im = ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
    ax.set_title(method.replace('_',' '))
    ax.set_xlabel('Predicted fine class'); ax.set_ylabel('True fine class')
fig.colorbar(im, ax=axes, label='Per-class fraction')
fig.suptitle('CIFAR-100 clean test confusion matrices — seed 0')
fig.tight_layout(); plt.show()''')

md('''## Interpretation limits and next decision

Compare the hierarchy against both the original ResNet and the newly fitted flat linear head. The flat-linear vs coarse-to-fine comparison isolates classifier-head structure on the same frozen features; the original ResNet is a contextual reference with its jointly trained head. If hierarchy improves only some classes, report that alongside overall accuracy and macro recall. A result here does not establish improved calibration, abstention, corruption robustness, OOD rejection, or a 95% conditional-accuracy guarantee. Those require a separate evaluation of this changed predictor with thresholds chosen on calibration data.''')

notebook = {'cells': cells, 'metadata': {'colab': {'name': 'phase3_hierarchy_colab.ipynb', 'provenance': []},
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4, 'nbformat_minor': 5}
(ROOT / 'notebooks' / 'phase3_hierarchy_colab.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
print('Wrote phase3_hierarchy_colab.ipynb')
