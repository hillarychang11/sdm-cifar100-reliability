"""Persist deterministic, complete features/logits with original sample IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from data import cifar_datasets, make_loader, CIFAR100C, svhn_dataset, CORRUPTIONS
from model import build_model


@torch.no_grad()
def save_split(model, dataset, name, out, device, ids, batch_size=256, workers=2):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.lib.format.open_memmap(out / f'{name}_{key}.npy', mode='w+', dtype=dtype, shape=shape)
              for key, dtype, shape in [('logits', 'float32', (len(dataset), 100)),
                                        ('features', 'float32', (len(dataset), 512)),
                                        ('labels', 'int64', (len(dataset),))]}
    model.eval()
    offset = 0
    for x, y in make_loader(dataset, batch_size, workers):
        logits, features = model(x.to(device), return_features=True)
        end = offset + len(y)
        arrays['logits'][offset:end] = logits.cpu().numpy()
        arrays['features'][offset:end] = features.cpu().numpy()
        arrays['labels'][offset:end] = y.numpy()
        offset = end
    assert offset == len(dataset) == len(ids)
    for arr in arrays.values():
        arr.flush()
        assert np.isfinite(arr).all()
    np.save(out / f'{name}_ids.npy', ids)
    # SVHN digit IDs are not CIFAR classes; there is no CIFAR accuracy for SVHN.
    accuracy = None if name == 'test_svhn' else float((arrays['logits'].argmax(1) == arrays['labels']).mean())
    result = dict(n=offset, accuracy=accuracy, is_ood=name == 'test_svhn')
    print(name, result, flush=True)
    return result


def extract_all(checkpoint, root='data', corruptions=CORRUPTIONS, workers=2, batch_size=256):
    checkpoint = Path(checkpoint)
    out = checkpoint.parent / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    manifest_path.unlink(missing_ok=True)  # completion marker is written only after every split succeeds
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    ds, indices = cifar_datasets(root, ck['config']['split_seed'])
    saved = np.load(checkpoint.parent / 'split_indices.npz')
    for key in indices:
        assert np.array_equal(saved[key], indices[key]), 'Checkpoint split mismatch'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model().to(device)
    model.load_state_dict(ck['model_state_dict'])
    manifest = dict(config=ck['config'], checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    checkpoint_epoch=ck['epoch']+1, splits={})
    def run(name, dataset, ids):
        manifest['splits'][name] = save_split(model, dataset, name, out, device, ids, batch_size, workers)
    for name, dataset in ds.items():
        run(name, dataset, indices[name] if name in indices else np.arange(len(dataset)))
    svhn = svhn_dataset(root)
    run('test_svhn', svhn, np.arange(len(svhn)))
    for corruption in corruptions:
        for severity in range(1, 6):
            dataset = CIFAR100C(root, corruption, severity)
            assert np.array_equal(dataset.labels, ds['test_clean'].targets), 'Corruption labels must match clean test order'
            run(f'test_c_{corruption}_sev{severity}', dataset, np.arange(len(dataset)))
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--root', default='data')
    p.add_argument('--corruptions', nargs='*', default=list(CORRUPTIONS))
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=256)
    extract_all(**vars(p.parse_args()))
