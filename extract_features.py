"""
Runs a trained checkpoint over every dataset split and saves logits +
penultimate features + true labels to disk as .npy files.

Every reliability method (softmax, temperature scaling, feature distance,
SDM) is computed from these same saved arrays -- this is what makes the
comparison in your Slide 12 pipeline fair: every method sees the exact
same model outputs.

Usage:
    python extract_features.py --checkpoint checkpoints/resnet18_seed0.pt
"""

import argparse
import os
import numpy as np
import torch

from data import get_cifar100_splits, get_svhn_loader, get_cifar100c_loader
from model import build_model


@torch.no_grad()
def extract(model, loader, device):
    all_logits, all_features, all_labels = [], [], []
    model.eval()
    for images, labels in loader:
        images = images.to(device)
        logits, features = model(images, return_features=True)
        all_logits.append(logits.cpu().numpy())
        all_features.append(features.cpu().numpy())
        all_labels.append(labels.numpy())
    return (np.concatenate(all_logits),
            np.concatenate(all_features),
            np.concatenate(all_labels))


def save_split(name, logits, features, labels, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{name}_logits.npy"), logits)
    np.save(os.path.join(out_dir, f"{name}_features.npy"), features)
    np.save(os.path.join(out_dir, f"{name}_labels.npy"), labels)
    print(f"Saved {name}: logits {logits.shape}, features {features.shape}, "
          f"labels {labels.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="outputs")
    # Space-separated corruption names to extract, e.g.:
    #   --corruptions gaussian_noise motion_blur jpeg_compression
    parser.add_argument("--corruptions", type=str, nargs="*", default=[])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=100).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}, "
          f"cal acc {ckpt['cal_acc']:.4f}")

    # --- CIFAR-100: train (for SDM's similarity lookup), calibration, test ---
    train_loader, cal_loader, test_loader = get_cifar100_splits(batch_size=256)

    logits, features, labels = extract(model, train_loader, device)
    save_split("train", logits, features, labels, args.out_dir)

    logits, features, labels = extract(model, cal_loader, device)
    save_split("cal", logits, features, labels, args.out_dir)

    logits, features, labels = extract(model, test_loader, device)
    save_split("test_clean", logits, features, labels, args.out_dir)

    # --- SVHN: out-of-distribution ---
    svhn_loader = get_svhn_loader(batch_size=256)
    logits, features, labels = extract(model, svhn_loader, device)
    save_split("test_svhn", logits, features, labels, args.out_dir)

    # --- CIFAR-100-C: each requested corruption x severity combination ---
    for corruption in args.corruptions:
        for severity in range(1, 6):
            loader = get_cifar100c_loader(corruption, severity, batch_size=256)
            logits, features, labels = extract(model, loader, device)
            save_split(f"test_c_{corruption}_sev{severity}",
                       logits, features, labels, args.out_dir)


if __name__ == "__main__":
    main()
