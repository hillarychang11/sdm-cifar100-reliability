"""
Data loading for the SDM reliability project.

Provides three things:
  1. CIFAR-100 train / calibration / test splits (we carve calibration out of
     the official training set so test stays untouched).
  2. CIFAR-100-C (corrupted CIFAR-100) for the shift-evaluation phase.
  3. SVHN test set for the out-of-distribution (OOD) evaluation.

Run this file directly to download everything and print shapes:
    python data.py
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

DATA_ROOT = "./data"
SEED = 0

# CIFAR-100 per-channel mean/std (standard values used across most papers/repos)
CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)


def get_transforms():
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    eval_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    return train_tf, eval_tf


def get_cifar100_splits(cal_fraction=0.1, batch_size=128, num_workers=2):
    """
    Returns (train_loader, cal_loader, test_loader).

    IMPORTANT: cal_fraction is carved out of the official *training* set,
    never the test set. This keeps your final test numbers honest — the
    calibration set is used to fit temperature scaling / SDM thresholds,
    the test set is only ever touched once, at the very end.
    """
    train_tf, eval_tf = get_transforms()

    full_train = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=True, download=True, transform=train_tf
    )
    # A second copy with eval transforms, so the calibration subset doesn't
    # get train-time augmentation (crops/flips) applied to it.
    full_train_eval = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=True, download=True, transform=eval_tf
    )
    test_set = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=False, download=True, transform=eval_tf
    )

    n = len(full_train)
    rng = np.random.RandomState(SEED)
    indices = rng.permutation(n)
    n_cal = int(n * cal_fraction)
    cal_idx = indices[:n_cal]
    train_idx = indices[n_cal:]

    train_subset = Subset(full_train, train_idx)
    cal_subset = Subset(full_train_eval, cal_idx)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, drop_last=True)
    cal_loader = DataLoader(cal_subset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers)

    return train_loader, cal_loader, test_loader


def get_cifar100c_loader(corruption_name, severity, batch_size=128, num_workers=2):
    """
    CIFAR-100-C is NOT bundled with torchvision. Download it once with:

        wget https://zenodo.org/record/3555552/files/CIFAR-100-C.tar
        tar -xvf CIFAR-100-C.tar -C ./data/CIFAR-100-C

    Each corruption is a single .npy file of shape (50000, 32, 32, 3),
    ordered as 5 severities x 10,000 images, in the SAME order as the
    original CIFAR-100 test set. Labels are shared across all corruption
    files (labels.npy).

    corruption_name: e.g. "gaussian_noise", "motion_blur", "jpeg_compression"
    severity: int 1-5
    """
    c_root = os.path.join(DATA_ROOT, "CIFAR-100-C")
    images = np.load(os.path.join(c_root, f"{corruption_name}.npy"))
    labels = np.load(os.path.join(c_root, "labels.npy"))

    start = (severity - 1) * 10000
    end = severity * 10000
    images = images[start:end]
    labels = labels[start:end]

    _, eval_tf = get_transforms()

    class CIFAR100CDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(images)

        def __getitem__(self, idx):
            img = images[idx]  # HWC uint8
            img = eval_tf(torchvision.transforms.functional.to_pil_image(img))
            return img, int(labels[idx])

    ds = CIFAR100CDataset()
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def get_svhn_loader(batch_size=128, num_workers=2, split="test"):
    """
    SVHN test set, resized/normalized to match CIFAR-100's exact preprocessing
    so the two are directly comparable at the model's input.
    """
    _, eval_tf = get_transforms()
    ds = torchvision.datasets.SVHN(root=DATA_ROOT, split=split, download=True,
                                    transform=eval_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


if __name__ == "__main__":
    train_loader, cal_loader, test_loader = get_cifar100_splits()
    print(f"train batches: {len(train_loader)}, "
          f"cal batches: {len(cal_loader)}, "
          f"test batches: {len(test_loader)}")

    svhn_loader = get_svhn_loader()
    print(f"SVHN test batches: {len(svhn_loader)}")

    print("\nNote: CIFAR-100-C must be downloaded separately (see docstring "
          "in get_cifar100c_loader).")
