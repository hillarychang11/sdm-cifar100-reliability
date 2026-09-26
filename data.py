"""Phase 1 datasets and fixed, class-balanced train/validation/calibration splits."""
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)
CORRUPTIONS = ('gaussian_noise', 'motion_blur', 'jpeg_compression')


def get_transforms(training=False):
    ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if training else []
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def split_indices(labels, split_seed=42):
    """400 train, 50 validation, 50 calibration images per CIFAR-100 class."""
    rng = np.random.default_rng(split_seed)
    groups = {'train': [], 'val': [], 'cal': []}
    labels = np.asarray(labels)
    for cls in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == cls))
        if len(idx) != 500:
            raise ValueError('Expected the official CIFAR-100 training set (500/class).')
        groups['val'].extend(idx[:50])
        groups['cal'].extend(idx[50:100])
        groups['train'].extend(idx[100:])
    return {k: np.sort(v).astype(np.int64) for k, v in groups.items()}


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(ds, batch_size=128, workers=2, shuffle=False, seed=0):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      drop_last=False, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))


def cifar_datasets(root='data', split_seed=42, training=False):
    clean = datasets.CIFAR100(root, train=True, download=True, transform=get_transforms())
    indices = split_indices(clean.targets, split_seed)
    augmented = datasets.CIFAR100(root, train=True, transform=get_transforms(True)) if training else clean
    result = {k: Subset(augmented if k == 'train' else clean, idx) for k, idx in indices.items()}
    result['test_clean'] = datasets.CIFAR100(root, train=False, download=True, transform=get_transforms())
    return result, indices


class CIFAR100C(Dataset):
    """Memory-mapped corruption arrays; safe for worker processes on macOS/Colab."""
    def __init__(self, root, corruption, severity):
        if severity not in range(1, 6):
            raise ValueError('severity must be 1..5')
        self.path = Path(root) / 'CIFAR-100-C' / f'{corruption}.npy'
        self.images = np.load(self.path, mmap_mode='r')
        labels = np.load(self.path.with_name('labels.npy'))
        if self.images.shape != (50000, 32, 32, 3) or len(labels) not in (10000, 50000):
            raise ValueError('Unexpected CIFAR-100-C array shape')
        self.start = (severity - 1) * 10000
        self.labels = labels[:10000] if len(labels) == 10000 else labels[self.start:self.start+10000]
        self.transform = get_transforms()

    def __len__(self):
        return 10000

    def __getitem__(self, index):
        return self.transform(self.images[self.start + index].copy()), int(self.labels[index])


def svhn_dataset(root='data'):
    return datasets.SVHN(root, split='test', download=True, transform=get_transforms())


if __name__ == '__main__':
    ds, indices = cifar_datasets()
    for name, subset in ds.items():
        print(name, len(subset), tuple(subset[0][0].shape))
    print('SVHN test:', len(svhn_dataset()))
