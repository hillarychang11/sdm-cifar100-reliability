"""Fine-tune an ImageNet-22k ConvNeXt-Base on the Phase 1 CIFAR-100 split."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from data import split_indices, seed_worker

MODEL_ID = 'hf-hub:timm/convnext_base.fb_in22k'
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class IndexedDataset(Dataset):
    def __init__(self, dataset, ids):
        self.dataset = dataset
        self.ids = np.asarray(ids, dtype=np.int64)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image, label = self.dataset[int(self.ids[index])]
        return image, int(label), int(self.ids[index])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def make_datasets(root, split_seed=42):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_augmented = datasets.CIFAR100(root, train=True, download=True, transform=train_transform)
    train_eval = datasets.CIFAR100(root, train=True, download=False, transform=eval_transform)
    test_eval = datasets.CIFAR100(root, train=False, download=True, transform=eval_transform)
    indices = split_indices(train_augmented.targets, split_seed)
    result = {
        'train': Subset(train_augmented, indices['train']),
        'val': IndexedDataset(train_eval, indices['val']),
        'cal': IndexedDataset(train_eval, indices['cal']),
        'test_clean': IndexedDataset(test_eval, np.arange(len(test_eval))),
    }
    return result, indices, train_augmented.classes


def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels, _ids in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += torch.nn.functional.cross_entropy(logits, labels, reduction='sum').item()
        correct += int((logits.argmax(1) == labels).sum().item())
        total += len(labels)
    return {'loss': total_loss / total, 'accuracy': correct / total}


def make_optimizer(model, backbone_lr, head_lr, weight_decay):
    classifier = model.get_classifier()
    head_ids = {id(parameter) for parameter in classifier.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head = list(classifier.parameters())
    if not backbone or not head:
        raise RuntimeError('Could not separate ConvNeXt backbone and classifier parameters.')
    return torch.optim.AdamW([
        {'params': backbone, 'lr': backbone_lr},
        {'params': head, 'lr': head_lr},
    ], weight_decay=weight_decay)


def infer_and_save(model, dataset, name, out_dir, device, batch_size, workers):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    logits_parts, labels_parts, id_parts = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, labels, ids in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == 'cuda'):
                logits = model(images)
            logits_parts.append(logits.float().cpu().numpy())
            labels_parts.append(labels.numpy())
            id_parts.append(ids.numpy())
    logits = np.concatenate(logits_parts)
    labels = np.concatenate(labels_parts).astype(np.int64)
    ids = np.concatenate(id_parts).astype(np.int64)
    np.save(out_dir / f'{name}_logits.npy', logits)
    np.save(out_dir / f'{name}_labels.npy', labels)
    np.save(out_dir / f'{name}_ids.npy', ids)
    return logits, labels, ids


def diagnostics(labels, predictions, class_names):
    n_classes = len(class_names)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    rows = []
    for class_id, class_name in enumerate(class_names):
        tp = int(matrix[class_id, class_id])
        fn = int(matrix[class_id].sum() - tp)
        fp = int(matrix[:, class_id].sum() - tp)
        rows.append({'class_id': class_id, 'class_name': class_name,
                     'support': int(matrix[class_id].sum()), 'true_positive': tp,
                     'false_negative': fn, 'false_positive': fp,
                     'recall': tp / (tp + fn) if tp + fn else np.nan,
                     'precision': tp / (tp + fp) if tp + fp else np.nan})
    pairs = []
    for actual, predicted in zip(*np.where(matrix > 0)):
        if actual != predicted:
            pairs.append({'actual_id': int(actual), 'actual_class': class_names[actual],
                          'predicted_id': int(predicted), 'predicted_class': class_names[predicted],
                          'count': int(matrix[actual, predicted])})
    pairs.sort(key=lambda row: (-row['count'], row['actual_id'], row['predicted_id']))
    return pd.DataFrame(rows), pd.DataFrame(pairs), matrix


def run_seed(*, root, output_root, seed, split_seed=42, epochs=20, batch_size=16,
             workers=2, backbone_lr=1e-5, head_lr=1e-3, weight_decay=0.05,
             model_id=MODEL_ID, resume=True):
    import timm

    if epochs < 1 or batch_size < 1 or workers < 0:
        raise ValueError('epochs/batch_size must be positive and workers nonnegative')
    seed_everything(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(output_root) / f'seed{seed}'
    outputs = out / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    datasets_by_split, indices, class_names = make_datasets(root, split_seed)
    np.savez(out / 'split_indices.npz', **indices)
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(datasets_by_split['train'], batch_size=batch_size, shuffle=True,
                              num_workers=workers, pin_memory=device.type == 'cuda',
                              worker_init_fn=seed_worker, generator=train_generator,
                              drop_last=False, persistent_workers=workers > 0)
    val_loader = DataLoader(datasets_by_split['val'], batch_size=batch_size * 2, shuffle=False,
                            num_workers=workers, pin_memory=device.type == 'cuda')
    config = dict(seed=seed, split_seed=split_seed, epochs=epochs, batch_size=batch_size,
                  workers=workers, backbone_lr=backbone_lr, head_lr=head_lr,
                  weight_decay=weight_decay, model_id=model_id, image_size=IMAGE_SIZE,
                  train_size=len(indices['train']), val_size=len(indices['val']),
                  calibration_size=len(indices['cal']))
    model = timm.create_model(model_id, pretrained=True, num_classes=100).to(device)
    optimizer = make_optimizer(model, backbone_lr, head_lr, weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda')
    history, best, best_epoch, start = [], -1.0, -1, 0
    last_path = out / 'last.pt'
    if resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location='cpu', weights_only=False)
        if checkpoint['config'] != config:
            raise ValueError('Resume configuration differs; use a new output folder.')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        history, best, best_epoch = checkpoint['history'], checkpoint['best_val_accuracy'], checkpoint['best_epoch']
        start = checkpoint['epoch'] + 1
        torch.set_rng_state(checkpoint['torch_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        random.setstate(checkpoint['python_rng'])
        if device.type == 'cuda' and checkpoint['cuda_rng']:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        train_generator.set_state(checkpoint['loader_rng'])
    for epoch in range(start, epochs):
        epoch_start = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == 'cuda'):
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(labels)
            correct += int((logits.detach().argmax(1) == labels).sum().item())
            seen += len(labels)
        scheduler.step()
        val = evaluate(model, val_loader, device)
        row = dict(epoch=epoch + 1, train_loss=loss_sum / seen,
                   train_accuracy=correct / seen, val_loss=val['loss'],
                   val_accuracy=val['accuracy'], seconds=time.time() - epoch_start,
                   backbone_lr=optimizer.param_groups[0]['lr'], head_lr=optimizer.param_groups[1]['lr'])
        history.append(row)
        if val['accuracy'] > best:
            best, best_epoch = val['accuracy'], epoch
            atomic_torch_save({'model_state_dict': model.state_dict(), 'config': config,
                               'epoch': epoch, 'val_accuracy': best}, out / 'best.pt')
        state = dict(model_state_dict=model.state_dict(), config=config, epoch=epoch,
                      optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                      scaler_state_dict=scaler.state_dict(), history=history,
                      best_val_accuracy=best, best_epoch=best_epoch,
                      torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                      python_rng=random.getstate(),
                      cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                      loader_rng=train_generator.get_state())
        atomic_torch_save(state, last_path)
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        print(f"seed={seed} epoch={epoch + 1}/{epochs} train={correct / seen:.4f} "
              f"val={val['accuracy']:.4f} best={best:.4f}", flush=True)
    (out / 'history.json').write_text(json.dumps(history, indent=2))

    best_checkpoint = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    model.eval()
    calibration = infer_and_save(model, datasets_by_split['cal'], 'cal', outputs, device,
                                 batch_size * 2, workers)
    test = infer_and_save(model, datasets_by_split['test_clean'], 'test_clean', outputs,
                          device, batch_size * 2, workers)
    test_logits, test_labels, _ = test
    predictions = test_logits.argmax(1)
    accuracy = float(np.mean(predictions == test_labels))
    per_class, pairs, matrix = diagnostics(test_labels, predictions, class_names)
    per_class.to_csv(outputs / 'test_clean_per_class.csv', index=False)
    pairs.to_csv(outputs / 'test_clean_error_pairs.csv', index=False)
    np.save(outputs / 'test_clean_confusion.npy', matrix)
    metadata = dict(config=config, checkpoint_epoch=int(best_checkpoint['epoch']) + 1,
                    best_val_accuracy=float(best_checkpoint['val_accuracy']),
                    test_clean_accuracy=accuracy, class_names=class_names,
                    checkpoint_sha256=hashlib.sha256((out / 'best.pt').read_bytes()).hexdigest(),
                    calibration_n=len(calibration[1]), test_n=len(test_labels),
                    pretraining='ImageNet-22k (timm/convnext_base.fb_in22k)',
                    torch_version=torch.__version__,
                    torchvision_version=__import__('torchvision').__version__,
                    timm_version=timm.__version__,
                    gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                    normalization={'mean': IMAGENET_MEAN, 'std': IMAGENET_STD},
                    test_accuracy_is_empirical=True)
    (outputs / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    print(f"seed={seed} best_epoch={metadata['checkpoint_epoch']} "
          f"val={metadata['best_val_accuracy']:.4f} clean_test={accuracy:.4f}", flush=True)
    return metadata


def run(root, output_root, seeds=(0, 1), **kwargs):
    rows = [run_seed(root=root, output_root=output_root, seed=seed, **kwargs) for seed in seeds]
    summary = pd.DataFrame([{'seed': row['config']['seed'], 'model': row['config']['model_id'],
                             'best_epoch': row['checkpoint_epoch'],
                             'best_val_accuracy': row['best_val_accuracy'],
                             'clean_test_accuracy': row['test_clean_accuracy']} for row in rows])
    summary.to_csv(Path(output_root) / 'summary_by_seed.csv', index=False)
    summary.agg({'best_val_accuracy': ['mean', 'std'],
                 'clean_test_accuracy': ['mean', 'std']}).to_csv(Path(output_root) / 'summary_mean_std.csv')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data')
    parser.add_argument('--output_root', default='runs/convnext_base_in22k')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--backbone_lr', type=float, default=1e-5)
    parser.add_argument('--head_lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--model_id', default=MODEL_ID)
    parser.add_argument('--no_resume', action='store_true')
    args = parser.parse_args()
    run(args.root, args.output_root, seeds=args.seeds, epochs=args.epochs,
        batch_size=args.batch_size, workers=args.workers,
        backbone_lr=args.backbone_lr, head_lr=args.head_lr,
        weight_decay=args.weight_decay, model_id=args.model_id,
        resume=not args.no_resume)
