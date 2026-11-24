"""Build a Colab notebook that resumes only ConvNeXt seed 1 and writes its exports."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def add(kind, source):
    cell = {
        "cell_type": kind,
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add("markdown", """# Resume ConvNeXt seed 1 and regenerate its exports

This notebook targets only `seed1` in `MyDrive/sdm_cifar100/convnext_base_in22k/seed1`. It resumes from `last.pt` using the original configuration. If the checkpoint is already at epoch 20, the training loop is skipped and the missing calibration/test exports and manifest are recreated from `best.pt`. It never starts seed 0 and does not overwrite seed-0 artifacts.

After this completes, run `convnext_reliability_colab.ipynb` with both seeds selected. Use a GPU runtime.""")

add("code", """import importlib.util, subprocess, sys
missing = [name for name in ("timm", "scipy", "pandas", "tqdm")
           if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("Training dependencies ready")""")

add("markdown", """## Mount Drive and verify the existing seed-1 checkpoint

Choose the Berkeley account that contains the checkpoint. This cell verifies the expected Drive path and prints the saved epoch history before any training starts.""")

add("code", """import json
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive", force_remount=True)
OUTPUT_ROOT = Path("/content/drive/MyDrive/sdm_cifar100/convnext_base_in22k")
SEED_ROOT = OUTPUT_ROOT / "seed1"
for name in ("best.pt", "last.pt", "history.json", "split_indices.npz"):
    path = SEED_ROOT / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing existing seed-1 checkpoint file: {path}")
history = json.loads((SEED_ROOT / "history.json").read_text())
if not history:
    raise ValueError("history.json is empty; stop and inspect the checkpoint folder.")
last_saved_epoch = int(history[-1]["epoch"])
print("Seed 1 folder:", SEED_ROOT)
print(f"Saved history: {len(history)} epochs; latest recorded epoch: {last_saved_epoch}/20")
print("The next cell runs only seed 1 and resumes from last.pt.")""")

modules = {
    "data.py": (ROOT / 'src' / "data.py").read_text(),
    "convnext_finetune.py": (ROOT / 'src' / "convnext_finetune.py").read_text(),
}
bootstrap = """from pathlib import Path
import sys

MODULES = """ + repr(modules) + """
SOURCE_ROOT = Path("/content/convnext_seed1_resume_source")
SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
for name, source in MODULES.items():
    (SOURCE_ROOT / name).write_text(source)
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))
print("Bundled training code ready:", sorted(MODULES))
"""
add("markdown", """## Prepare the training code and unchanged resume configuration

The code is bundled in this notebook, so cloning the private GitHub repository is not required. Keep these hyperparameters unchanged; the checkpoint loader rejects a configuration mismatch.""")
add("code", bootstrap)

add("code", """from pathlib import Path
import torch
from convnext_finetune import run_seed, MODEL_ID

SEED = 1
SPLIT_SEED = 42
EPOCHS = 20
BATCH_SIZE = 16
WORKERS = 2
BACKBONE_LR = 1e-5
HEAD_LR = 1e-3
WEIGHT_DECAY = 0.05
MODEL_ID = "hf-hub:timm/convnext_base.fb_in22k"
DATA_ROOT = Path("/content/sdm_data")

assert torch.cuda.is_available(), "Select a GPU runtime before resuming seed 1."
result = run_seed(
    root=DATA_ROOT,
    output_root=OUTPUT_ROOT,
    seed=SEED,
    split_seed=SPLIT_SEED,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    workers=WORKERS,
    backbone_lr=BACKBONE_LR,
    head_lr=HEAD_LR,
    weight_decay=WEIGHT_DECAY,
    model_id=MODEL_ID,
    resume=True,
)
print("Finished seed:", result["config"]["seed"])
print("Best epoch:", result["checkpoint_epoch"])
print("Best validation accuracy:", result["best_val_accuracy"])
print("Clean test accuracy:", result["test_clean_accuracy"])""")

add("markdown", """## Verify that seed-1 exports are complete

This check verifies the checkpoint hash, calibration/test arrays, and original sample IDs. Continue to the reliability notebook only if every check passes.""")
add("code", """import hashlib, json
import numpy as np

outputs = SEED_ROOT / "outputs"
required = [
    "manifest.json",
    "cal_logits.npy", "cal_labels.npy", "cal_ids.npy",
    "test_clean_logits.npy", "test_clean_labels.npy", "test_clean_ids.npy",
]
missing = [name for name in required if not (outputs / name).is_file()]
if missing:
    raise FileNotFoundError("Seed-1 exports still missing: " + ", ".join(missing))

manifest = json.loads((outputs / "manifest.json").read_text())
checkpoint_hash = hashlib.sha256((SEED_ROOT / "best.pt").read_bytes()).hexdigest()
if manifest.get("checkpoint_sha256") != checkpoint_hash:
    raise ValueError("Seed-1 manifest does not match best.pt")
if int(manifest["config"]["seed"]) != 1 or int(manifest["config"]["split_seed"]) != 42:
    raise ValueError("Seed-1 manifest has an unexpected seed or split")

with np.load(SEED_ROOT / "split_indices.npz", allow_pickle=False) as splits:
    cal_ids = np.load(outputs / "cal_ids.npy")
    test_ids = np.load(outputs / "test_clean_ids.npy")
    if not np.array_equal(cal_ids, splits["cal"]):
        raise ValueError("Exported calibration IDs differ from split_indices.npz")
    if not np.array_equal(test_ids, np.arange(10000)):
        raise ValueError("Exported clean-test IDs are unexpected")
for split, n in (("cal", 5000), ("test_clean", 10000)):
    logits = np.load(outputs / f"{split}_logits.npy", mmap_mode="r")
    labels = np.load(outputs / f"{split}_labels.npy", mmap_mode="r")
    if logits.shape != (n, 100) or labels.shape != (n,):
        raise ValueError(f"Unexpected {split} export shapes: {logits.shape}, {labels.shape}")

print("Seed 1 checkpoint and exports verified.")
print("Next: open the reliability notebook, run Setup, confirm seeds [0, 1], then evaluate.")""")

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"name": "resume_seed1_export_colab.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
(ROOT / 'notebooks' / "resume_seed1_export_colab.ipynb").write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
)
print("Wrote resume_seed1_export_colab.ipynb")
