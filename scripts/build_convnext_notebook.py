"""Build a self-contained Colab notebook for the ConvNeXt-Base accuracy run."""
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


def md(source):
    add('markdown', source)


def code(source):
    add('code', source)


md('''# ConvNeXt-Base accuracy experiment — CIFAR-100

This is a separate, controlled fine-tuning experiment prompted by the team’s suggestion to use an ImageNet-22k-pretrained ConvNeXt-Base and a smaller learning rate for the backbone than for the new 100-class head. It uses the existing Phase 1 split policy: 40,000 training images, 5,000 validation images, 5,000 calibration images, and the untouched 10,000-image official test split. It runs seeds 0 and 1 and does not drop low-performing classes.

The chosen checkpoint is `timm/convnext_base.fb_in22k`, whose model card identifies ImageNet-22k pretraining. It is **not** the variant additionally fine-tuned on ImageNet-1k. This records the pretraining dataset but cannot prove that benchmark images or near-duplicates were absent from pretraining. Do not use this pretrained model to make an unqualified OOD-leakage claim. See the [model card](https://huggingface.co/timm/convnext_base.fb_in22k).

This run measures clean CIFAR-100 classification accuracy and classwise errors. It does not promise 90% accuracy, evaluate OOD rejection, or automatically plug into the existing ResNet-specific Phase 2 evaluator.''')

code('''import importlib.util, subprocess, sys
if importlib.util.find_spec('timm') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'timm'])
print('timm is available')''')

code('''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import torch, torchvision, timm

SEEDS = [0, 1]
SPLIT_SEED = 42
EPOCHS = 20
BATCH_SIZE = 16  # lower to 8 if the selected Colab GPU runs out of memory
WORKERS = 2
BACKBONE_LR = 1e-5
HEAD_LR = 1e-3
WEIGHT_DECAY = 0.05
MODEL_ID = 'hf-hub:timm/convnext_base.fb_in22k'
DATA_ROOT = Path('/content/sdm_data')
OUTPUT_ROOT = Path('/content/drive/MyDrive/sdm_cifar100/convnext_base_in22k')
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print('torch:', torch.__version__, 'torchvision:', torchvision.__version__, 'timm:', timm.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')
print('Output:', OUTPUT_ROOT)''')

modules = {name: (ROOT / 'src' / name).read_text() for name in ('data.py', 'convnext_finetune.py')}
code('''MODULES = ''' + repr(modules) + '''
SOURCE = Path('/content/convnext_phase_source')
SOURCE.mkdir(exist_ok=True)
import sys
for filename, text in MODULES.items():
    (SOURCE / filename).write_text(text)
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from convnext_finetune import run, MODEL_ID as DEFAULT_MODEL_ID
assert MODEL_ID == DEFAULT_MODEL_ID
print('Bundled training code ready:', list(MODULES))''')

md('''## Train and validate

The entire pretrained backbone is fine-tuned at `1e-5`; the randomly initialized CIFAR-100 classification head uses `1e-3`. AdamW and cosine learning-rate decay are used for 20 epochs by default. The best checkpoint for each seed is selected using validation accuracy only. Checkpoints are written to Drive and can resume at epoch boundaries if the configuration is unchanged. Use a GPU runtime; the Base model is large and processes 224×224 inputs. If memory is exhausted, lower `BATCH_SIZE` and rerun with a fresh output folder because batch size is part of the resume configuration.

Calibration data is excluded from training and validation selection. It is saved for later confidence calibration. The test set is read only after the best validation checkpoint is selected.''')

code('''assert torch.cuda.is_available(), 'Select a GPU runtime before training.'
results = run(root=DATA_ROOT, output_root=OUTPUT_ROOT, seeds=SEEDS,
              split_seed=SPLIT_SEED, epochs=EPOCHS, batch_size=BATCH_SIZE,
              workers=WORKERS, backbone_lr=BACKBONE_LR, head_lr=HEAD_LR,
              weight_decay=WEIGHT_DECAY, model_id=MODEL_ID, resume=True)
display(results.style.format(precision=4))
display(pd.read_csv(OUTPUT_ROOT/'summary_mean_std.csv'))''')

md('''## Review accuracy and class errors

Read accuracy across both seeds, the validation-selected epoch, and class-level precision/recall together. For a class, false negatives are true examples classified elsewhere; false positives are other classes predicted as it. Keep all classes in the primary result. A reduced-class run is a different task and should be labeled as a secondary diagnostic.''')

code('''fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for seed in SEEDS:
    history = pd.read_json(OUTPUT_ROOT/f'seed{seed}'/'history.json')
    axes[0].plot(history.epoch, history.train_accuracy, label=f'train seed {seed}')
    axes[0].plot(history.epoch, history.val_accuracy, linestyle='--', label=f'val seed {seed}')
    axes[1].plot(history.epoch, history.train_loss, label=f'train seed {seed}')
    axes[1].plot(history.epoch, history.val_loss, linestyle='--', label=f'val seed {seed}')
axes[0].set(xlabel='Epoch', ylabel='Accuracy', title='Train and validation accuracy')
axes[1].set(xlabel='Epoch', ylabel='Cross-entropy', title='Train and validation loss')
for ax in axes: ax.legend()
fig.tight_layout(); fig.savefig(OUTPUT_ROOT/'training_curves.png', dpi=160); plt.show()

for seed in SEEDS:
    classes = pd.read_csv(OUTPUT_ROOT/f'seed{seed}'/'outputs'/'test_clean_per_class.csv')
    print(f'Lowest-recall classes, seed {seed}')
    display(classes.sort_values('recall').head(15))
    pairs = pd.read_csv(OUTPUT_ROOT/f'seed{seed}'/'outputs'/'test_clean_error_pairs.csv')
    print(f'Most frequent directed confusions, seed {seed}')
    display(pairs.head(15))''')

md('''## What to report

Report the measured mean and sample standard deviation across two seeds, then compare with the saved Phase 1 ResNet-18 result (75.34% clean test accuracy, mean across its two seeds) only as a baseline reference. The ConvNeXt outputs include calibration logits and labels plus clean test logits, predictions, class diagnostics, and checkpoints. They do not include train features or shifted/OOD predictions; extending the Phase 2 comparison requires architecture-aware feature extraction and evaluation. Do not select model settings based on the test results.''')

notebook = {'cells': cells, 'metadata': {
    'colab': {'name': 'convnext_base_cifar100_colab.ipynb', 'provenance': []},
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4, 'nbformat_minor': 5}
(ROOT / 'notebooks' / 'convnext_base_cifar100_colab.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
print('Wrote convnext_base_cifar100_colab.ipynb')
