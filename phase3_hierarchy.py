"""Phase 3: compare flat and CIFAR-100 coarse-to-fine linear heads.

The image encoder is the frozen Phase 1 ResNet-18. This isolates the effect of
the classifier head and uses cached features, avoiding another backbone run.
"""
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def cifar100_hierarchy(fine_labels, coarse_labels):
    """Return the official fine->coarse map and fine labels grouped by coarse ID."""
    fine = np.asarray(fine_labels, dtype=np.int64)
    coarse = np.asarray(coarse_labels, dtype=np.int64)
    if fine.shape != (50000,) or coarse.shape != (50000,):
        raise ValueError('Expected official CIFAR-100 training fine/coarse labels.')
    mapping = np.full(100, -1, dtype=np.int64)
    for fine_id in range(100):
        values = np.unique(coarse[fine == fine_id])
        if len(values) != 1:
            raise ValueError(f'Fine class {fine_id} does not map to exactly one coarse class.')
        mapping[fine_id] = values[0]
    groups = [np.flatnonzero(mapping == coarse_id) for coarse_id in range(20)]
    if any(len(group) != 5 for group in groups):
        raise ValueError('Expected 20 official coarse groups with five fine classes each.')
    return mapping, groups


def load_official_coarse_labels(data_root):
    """Read coarse labels from the official CIFAR-100 training pickle."""
    path = Path(data_root) / 'cifar-100-python' / 'train'
    if not path.exists():
        raise FileNotFoundError(f'Official CIFAR-100 training file not found: {path}')
    with path.open('rb') as stream:
        raw = pickle.load(stream, encoding='latin1')
    key = 'coarse_labels' if 'coarse_labels' in raw else b'coarse_labels'
    if key not in raw:
        raise ValueError('Official CIFAR-100 training file has no coarse_labels field.')
    return np.asarray(raw[key], dtype=np.int64)


class FlatHead(nn.Module):
    def __init__(self, feature_dim=512, classes=100):
        super().__init__()
        self.linear = nn.Linear(feature_dim, classes)

    def forward(self, x):
        return self.linear(x)


class HierarchicalHead(nn.Module):
    """Coarse classifier followed by one five-way expert per coarse group."""
    def __init__(self, groups, feature_dim=512):
        super().__init__()
        self.groups = [np.asarray(g, dtype=np.int64) for g in groups]
        self.coarse = nn.Linear(feature_dim, len(self.groups))
        self.experts = nn.ModuleList(nn.Linear(feature_dim, len(g)) for g in self.groups)

    def forward(self, x):
        return self.coarse(x), [head(x) for head in self.experts]

    @torch.no_grad()
    def predict(self, x):
        coarse_logits, expert_logits = self(x)
        chosen_coarse = coarse_logits.argmax(dim=1)
        fine_pred = torch.empty_like(chosen_coarse)
        for coarse_id, group in enumerate(self.groups):
            rows = torch.nonzero(chosen_coarse == coarse_id, as_tuple=True)[0]
            if rows.numel():
                local = expert_logits[coarse_id][rows].argmax(dim=1)
                fine_pred[rows] = torch.as_tensor(group, device=x.device)[local]
        return fine_pred, chosen_coarse


def train_head(model, features, fine_labels, coarse_labels, *, hierarchical,
               epochs=100, batch_size=1024, learning_rate=1e-2,
               weight_decay=1e-4, patience=12, device=None):
    """Train using train features; select epoch on validation fine accuracy."""
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError('epochs, batch_size, and patience must be positive.')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = model.to(device)
    x_train = torch.as_tensor(np.asarray(features['train']), dtype=torch.float32)
    y_train = torch.as_tensor(np.asarray(fine_labels['train']), dtype=torch.long)
    c_train = torch.as_tensor(np.asarray(coarse_labels['train']), dtype=torch.long)
    x_val = torch.as_tensor(np.asarray(features['val']), dtype=torch.float32, device=device)
    y_val = torch.as_tensor(np.asarray(fine_labels['val']), dtype=torch.long, device=device)
    loader = DataLoader(TensorDataset(x_train, y_train, c_train), batch_size=batch_size,
                        shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_acc, best_epoch, best_state, stale = -1., 0, None, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, cb in loader:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            optimizer.zero_grad(set_to_none=True)
            if hierarchical:
                coarse_logits, expert_logits = model(xb)
                loss = nn.functional.cross_entropy(coarse_logits, cb)
                fine_loss = loss.new_zeros(())
                for coarse_id, group in enumerate(model.groups):
                    rows = torch.nonzero(cb == coarse_id, as_tuple=True)[0]
                    if rows.numel():
                        group_tensor = torch.as_tensor(group, device=device)
                        local_y = (yb[rows, None] == group_tensor[None, :]).long().argmax(1)
                        fine_loss = fine_loss + nn.functional.cross_entropy(
                            expert_logits[coarse_id][rows], local_y) * (rows.numel() / len(yb))
                loss = loss + fine_loss
            else:
                loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        if hierarchical:
            pred, _ = model.predict(x_val)
        else:
            pred = model(x_val).argmax(1)
        val_acc = (pred == y_val).float().mean().item()
        history.append({'epoch': epoch, 'val_fine_accuracy': val_acc})
        if val_acc > best_acc:
            best_acc, best_epoch, stale = val_acc, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, {'best_epoch': best_epoch, 'best_val_fine_accuracy': best_acc,
                   'history': history}


def predict(model, features, hierarchical=False, batch_size=4096, device=None):
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = model.to(device).eval()
    x = torch.as_tensor(np.asarray(features), dtype=torch.float32)
    preds = []
    for start in range(0, len(x), batch_size):
        xb = x[start:start + batch_size].to(device)
        if hierarchical:
            pred, _ = model.predict(xb)
        else:
            pred = model(xb).argmax(1)
        preds.append(pred.cpu().numpy())
    return np.concatenate(preds)


def classification_diagnostics(labels, predictions, class_names=None):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.shape != predictions.shape or labels.ndim != 1:
        raise ValueError('labels and predictions must be equal-length vectors.')
    n_classes = max(int(labels.max()), int(predictions.max())) + 1
    names = list(class_names) if class_names is not None else [str(i) for i in range(n_classes)]
    if len(names) != n_classes:
        raise ValueError('class_names length must match the observed class count.')
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    tp = np.diag(matrix)
    rows = []
    for class_id in range(n_classes):
        rows.append({'class_id': class_id, 'class_name': names[class_id],
                     'support': int(support[class_id]), 'true_positive': int(tp[class_id]),
                     'false_negative': int(support[class_id] - tp[class_id]),
                     'false_positive': int(predicted_count[class_id] - tp[class_id]),
                     'recall': float(tp[class_id] / support[class_id]) if support[class_id] else np.nan,
                     'precision': float(tp[class_id] / predicted_count[class_id]) if predicted_count[class_id] else np.nan})
    pairs = []
    for actual, predicted in zip(*np.where(matrix > 0)):
        if actual != predicted:
            pairs.append({'actual_id': int(actual), 'actual_class': names[actual],
                          'predicted_id': int(predicted), 'predicted_class': names[predicted],
                          'count': int(matrix[actual, predicted])})
    pairs.sort(key=lambda row: (-row['count'], row['actual_id'], row['predicted_id']))
    summary = {'accuracy': float(tp.sum() / max(1, support.sum())),
               'macro_recall': float(np.nanmean([r['recall'] for r in rows])),
               'num_examples': int(support.sum()), 'num_classes': n_classes}
    return summary, pd.DataFrame(rows), matrix, pd.DataFrame(pairs)


def superclass_diagnostics(labels, predictions, fine_to_coarse):
    """Summarize fine-class errors at the CIFAR-100 superclass level."""
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    fine_to_coarse = np.asarray(fine_to_coarse, dtype=np.int64)

    if labels.ndim != 1 or predictions.shape != labels.shape:
        raise ValueError(
            'labels and predictions must be equal-length 1D vectors.'
        )

    if fine_to_coarse.shape != (100,):
        raise ValueError(
            'fine_to_coarse must contain one superclass ID for each of 100 fine classes.'
        )

    if np.any(labels < 0) or np.any(labels >= 100):
        raise ValueError('labels must be valid CIFAR-100 fine-class IDs.')

    if np.any(predictions < 0) or np.any(predictions >= 100):
        raise ValueError('predictions must be valid CIFAR-100 fine-class IDs.')

    true_coarse = fine_to_coarse[labels]
    predicted_coarse = fine_to_coarse[predictions]

    fine_correct = labels == predictions
    coarse_correct = true_coarse == predicted_coarse
    fine_errors = ~fine_correct

    error_count = int(fine_errors.sum())
    within_superclass_errors = int(
        (fine_errors & coarse_correct).sum()
    )
    cross_superclass_errors = int(
        (fine_errors & ~coarse_correct).sum()
    )

    if error_count:
        within_superclass_error_rate = (
            within_superclass_errors / error_count
        )
        cross_superclass_error_rate = (
            cross_superclass_errors / error_count
        )
    else:
        within_superclass_error_rate = 0.0
        cross_superclass_error_rate = 0.0

    matrix = np.zeros((20, 20), dtype=np.int64)
    np.add.at(matrix, (true_coarse, predicted_coarse), 1)

    summary = {
        'fine_accuracy': float(fine_correct.mean()),
        'superclass_accuracy': float(coarse_correct.mean()),
        'fine_errors': error_count,
        'within_superclass_errors': within_superclass_errors,
        'cross_superclass_errors': cross_superclass_errors,
        'within_superclass_error_rate': float(
            within_superclass_error_rate
        ),
        'cross_superclass_error_rate': float(
            cross_superclass_error_rate
        ),
    }

    return summary, matrix

def run_phase3(run_root, output_root, *, data_root='data', seeds=(0, 1),
               epochs=100, batch_size=1024, device=None):
    """Fit flat and hierarchical heads for each Phase 1 seed and export reports."""
    from torchvision.datasets import CIFAR100
    run_root, output_root = Path(run_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    dataset = CIFAR100(data_root, train=True, download=True)
    test_dataset = CIFAR100(data_root, train=False, download=True)
    source_coarse = load_official_coarse_labels(data_root)
    mapping, groups = cifar100_hierarchy(dataset.targets, source_coarse)
    names = dataset.classes
    if not np.array_equal(mapping[np.asarray(dataset.targets)], source_coarse):
        raise ValueError('Official fine/coarse label mapping is inconsistent.')
    all_summaries, all_classes = [], []
    reference_ids = None
    for seed in seeds:
        folder = run_root / f'seed{seed}' / 'outputs'
        arrays = {}
        for split in ('train', 'val', 'test_clean'):
            arrays[split] = {key: np.load(folder / f'{split}_{key}.npy', mmap_mode='r')
                             for key in ('features', 'labels', 'ids')}
            ids = np.asarray(arrays[split]['ids'])
            labels = np.asarray(arrays[split]['labels'])
            id_limit = 50000 if split in ('train', 'val') else 10000
            if ids.ndim != 1 or labels.shape != ids.shape or np.any((ids < 0) | (ids >= id_limit)):
                raise ValueError(f'Invalid {split} labels/IDs for seed {seed}.')
            canonical_labels = np.asarray(dataset.targets if split in ('train', 'val') else test_dataset.targets)
            if not np.array_equal(labels, canonical_labels[ids]):
                raise ValueError(f'{split} labels do not match CIFAR-100 source IDs (seed {seed}).')
            if arrays[split]['features'].shape != (len(ids), 512):
                raise ValueError(f'Unexpected {split} feature shape for seed {seed}.')
        current_ids = {split: np.asarray(arrays[split]['ids']) for split in ('train', 'val', 'test_clean')}
        if np.intersect1d(current_ids['train'], current_ids['val']).size:
            raise ValueError(f'Train and validation IDs overlap for seed {seed}.')
        if reference_ids is None:
            reference_ids = current_ids
        elif any(not np.array_equal(current_ids[split], reference_ids[split]) for split in current_ids):
            raise ValueError('Phase 1 seeds do not use the same train/validation/test sample IDs.')
        x = {split: arrays[split]['features'] for split in arrays}
        y = {split: np.asarray(arrays[split]['labels'], dtype=np.int64) for split in arrays}
        c = {split: source_coarse[np.asarray(arrays[split]['ids'], dtype=np.int64)] for split in arrays}
        reports = output_root / f'seed{seed}'
        reports.mkdir(parents=True, exist_ok=True)
        for method, is_hier in (('flat_linear', False), ('coarse_to_fine', True)):
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            model = HierarchicalHead(groups) if is_hier else FlatHead()
            model, fit = train_head(model, x, y, c, hierarchical=is_hier,
                                    epochs=epochs, batch_size=batch_size, device=device)
            pred = predict(model, x['test_clean'], hierarchical=is_hier, device=device)
            summary, per_class, confusion, pairs = classification_diagnostics(y['test_clean'], pred, names)
            superclass_summary, superclass_confusion = superclass_diagnostics(
                y['test_clean'],
                pred,
                mapping,
            )

            summary.update(superclass_summary)
            summary.update(seed=seed, method=method, best_epoch=fit['best_epoch'],
                           best_val_fine_accuracy=fit['best_val_fine_accuracy'])
            all_summaries.append(summary)
            per_class.insert(0, 'method', method); per_class.insert(0, 'seed', seed)
            all_classes.append(per_class)
            per_class.to_csv(reports / f'{method}_per_class.csv', index=False)
            pairs.to_csv(reports / f'{method}_error_pairs.csv', index=False)
            np.save(reports / f'{method}_confusion.npy', confusion)
            np.save(
                reports / f'{method}_superclass_confusion.npy',
                superclass_confusion,
            )
            torch.save({'model_state_dict': model.cpu().state_dict(), 'fit': fit,
                        'seed': seed, 'method': method, 'groups': groups}, reports / f'{method}.pt')
            print(f"seed={seed} {method}: test accuracy={summary['accuracy']:.4f}, "
                  f"macro recall={summary['macro_recall']:.4f}; selected epoch={fit['best_epoch']}", flush=True)
        # Report the original Phase 1 classifier on the same clean test examples.
        logits = np.load(folder / 'test_clean_logits.npy', mmap_mode='r')
        base_pred = np.asarray(logits).argmax(axis=1)
        baseline, per_class, confusion, pairs = classification_diagnostics(y['test_clean'], base_pred, names)
        superclass_summary, superclass_confusion = superclass_diagnostics(
            y['test_clean'],
            base_pred,
            mapping,
        )

        baseline.update(superclass_summary)
        baseline.update(seed=seed, method='phase1_flat_resnet18', best_epoch=np.nan,
                        best_val_fine_accuracy=np.nan)
        all_summaries.append(baseline)
        per_class.insert(0, 'method', 'phase1_flat_resnet18'); per_class.insert(0, 'seed', seed)
        all_classes.append(per_class)
        per_class.to_csv(reports / 'phase1_flat_resnet18_per_class.csv', index=False)
        pairs.to_csv(reports / 'phase1_flat_resnet18_error_pairs.csv', index=False)
        np.save(reports / 'phase1_flat_resnet18_confusion.npy', confusion)
        np.save(
            reports / 'phase1_flat_resnet18_superclass_confusion.npy',
            superclass_confusion,
        )
    pd.DataFrame(all_summaries).to_csv(output_root / 'summary_by_seed.csv', index=False)
    pd.concat(all_classes, ignore_index=True).to_csv(output_root / 'per_class_all_seeds.csv', index=False)
    report = pd.DataFrame(all_summaries).groupby('method').agg(
        accuracy_mean=('accuracy', 'mean'),
        accuracy_std=('accuracy', 'std'),
        macro_recall_mean=('macro_recall', 'mean'),
        macro_recall_std=('macro_recall', 'std'),

        superclass_accuracy_mean=('superclass_accuracy', 'mean'),
        superclass_accuracy_std=('superclass_accuracy', 'std'),

        within_superclass_error_rate_mean=(
            'within_superclass_error_rate',
            'mean',
        ),
        within_superclass_error_rate_std=(
            'within_superclass_error_rate',
            'std',
        ),

        cross_superclass_error_rate_mean=(
            'cross_superclass_error_rate',
            'mean',
        ),
        cross_superclass_error_rate_std=(
            'cross_superclass_error_rate',
            'std',
        ),
    ).reset_index()
    report.to_csv(output_root / 'summary_mean_std.csv', index=False)
    (output_root / 'README.txt').write_text(
        'Phase 3 compares the saved Phase 1 flat classifier with flat-linear and official CIFAR-100 coarse-to-fine heads on frozen Phase 1 features. Training uses train features; epoch selection uses validation features; clean test is evaluated once. This is an empirical head comparison, not an accuracy or reliability guarantee.\n')
    return report

