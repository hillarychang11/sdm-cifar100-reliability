"""Train a CIFAR ResNet-18, selecting checkpoints on validation only."""
import argparse
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from data import cifar_datasets, make_loader
from model import build_model


def set_seed(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss, correct, total = 0., 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += torch.nn.functional.cross_entropy(logits, y, reduction='sum').item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return {'loss': loss / total, 'accuracy': correct / total}


def atomic_save(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def train(root='data', run_dir='runs', seed=0, split_seed=42, epochs=100,
          batch_size=128, workers=2, lr=0.1, resume=True):
    if epochs < 1 or batch_size < 1 or workers < 0 or lr <= 0:
        raise ValueError('epochs/batch_size/lr must be positive and workers nonnegative')
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(run_dir) / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    ds, indices = cifar_datasets(root, split_seed, training=True)
    np.savez(out / 'split_indices.npz', **indices)
    loaders = {k: make_loader(ds[k], batch_size, workers, k == 'train', seed) for k in ('train', 'val')}
    model = build_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    config = dict(seed=seed, split_seed=split_seed, epochs=epochs, batch_size=batch_size, lr=lr, workers=workers)
    history, best, start = [], -1., 0
    latest = out / 'last.pt'
    if resume and latest.exists():
        ck = torch.load(latest, map_location='cpu', weights_only=False)  # own trusted checkpoint
        if ck['config'] != config:
            raise ValueError('Resume configuration differs; use a new run directory.')
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        history, best, start = ck['history'], ck['best_val_accuracy'], ck['epoch'] + 1
        torch.set_rng_state(ck['torch_rng'])
        random.setstate(ck['python_rng'])
        np.random.set_state(ck['numpy_rng'])
        if device.type == 'cuda' and ck['cuda_rng']:
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        for k in loaders:
            loaders[k].generator.set_state(ck['loader_rng'][k])
    for epoch in range(start, epochs):
        t0 = time.time()
        model.train()
        loss_sum, total, correct = 0., 0, 0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        scheduler.step()
        val = evaluate(model, loaders['val'], device)
        history.append(dict(epoch=epoch+1, train_loss=loss_sum/total, train_accuracy=correct/total,
                            val_loss=val['loss'], val_accuracy=val['accuracy'], seconds=time.time()-t0))
        if val['accuracy'] > best:
            best = val['accuracy']
            atomic_save(dict(model_state_dict=model.state_dict(), config=config,
                             epoch=epoch, val_accuracy=best), out / 'best.pt')
        atomic_save(dict(model_state_dict=model.state_dict(), config=config, epoch=epoch,
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), history=history,
                         best_val_accuracy=best, torch_rng=torch.get_rng_state(),
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                         loader_rng={k: v.generator.get_state() for k, v in loaders.items()}), latest)
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        print(f"seed={seed} epoch={epoch+1}/{epochs} train={correct/total:.3f} val={val['accuracy']:.3f}", flush=True)
    # Repair history if a disconnect occurred after saving the final checkpoint.
    (out / 'history.json').write_text(json.dumps(history, indent=2))
    return out / 'best.pt'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='data')
    p.add_argument('--run_dir', default='runs')
    for name, default in [('seed', 0), ('split_seed', 42), ('epochs', 100), ('batch_size', 128), ('workers', 2)]:
        p.add_argument('--'+name, type=int, default=default)
    train(**vars(p.parse_args()))
