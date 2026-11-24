"""Feature extraction and calibrated reliability evaluation for ConvNeXt CIFAR-100 runs.

This evaluates MSP, negative entropy, temperature-scaled MSP, and negative
distance to a training-set class centroid. It is a baseline evaluator, not SDM.
All threshold policies are fitted on a calibration subset and then frozen.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from baselines import maximum_softmax_probability, predictive_entropy, softmax
from reliability import (accepted_mask, centroid_fit, centroid_score,
                         choose_threshold, classification_report, ood_metrics,
                         risk_curve, expected_calibration_error)

METHODS = ('msp', 'negative_entropy', 'temperature', 'centroid_distance')
TARGETS = (0.90, 0.95)
EXTRACTION_VERSION = 2


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def calibration_partition(labels, seed=31415):
    """Split each calibration class in half for temperature vs threshold fitting."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    fit, policy = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) < 2:
            raise ValueError('Need at least two calibration examples per class')
        midpoint = len(indices) // 2
        fit.extend(indices[:midpoint])
        policy.extend(indices[midpoint:])
    return np.sort(fit), np.sort(policy)


def score_arrays(logits, features, temperature, centroids):
    logits = np.asarray(logits)
    features = np.asarray(features)
    scores = np.column_stack((
        maximum_softmax_probability(logits),
        -predictive_entropy(logits),
        maximum_softmax_probability(logits / temperature),
        centroid_score(features, centroids),
    ))
    if scores.shape != (len(logits), len(METHODS)) or not np.isfinite(scores).all():
        raise ValueError('Reliability scores must be finite and aligned')
    return scores


def validate_arrays(arrays, expected_n=None, classes=100):
    required = ('logits', 'features', 'labels', 'ids')
    if any(k not in arrays for k in required):
        raise ValueError('Feature cache is missing required arrays')
    logits, features = arrays['logits'], arrays['features']
    n = len(arrays['labels'])
    if expected_n is not None and n != expected_n:
        raise ValueError(f'Expected {expected_n} samples; found {n}')
    if logits.ndim != 2 or logits.shape != (n, classes):
        raise ValueError(f'Invalid logits shape: {logits.shape}')
    if features.ndim != 2 or features.shape[0] != n or features.shape[1] < 1:
        raise ValueError(f'Invalid features shape: {features.shape}')
    for key in ('labels', 'ids'):
        if arrays[key].shape != (n,) or not np.issubdtype(arrays[key].dtype, np.integer):
            raise ValueError(f'Invalid {key} array')
    for key in ('logits', 'features'):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f'{key} contain non-finite values')
    if len(np.unique(arrays['ids'])) != n:
        raise ValueError('Duplicate sample IDs')
    if np.any(arrays['labels'] < 0) or np.any(arrays['labels'] >= classes):
        raise ValueError('Labels outside CIFAR-100 class range')


def save_npz_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def split_fingerprint(checkpoint_hash, split, config):
    payload = dict(version=EXTRACTION_VERSION, checkpoint=checkpoint_hash,
                   split=split, config=config,
                   transform='resize-224-bicubic-imagenet-normalize-v1')
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def extract_loader(model, loader, device, feature_dim, use_amp=True, description='extract'):
    """Infer ordered logits/features/labels/IDs; batches may be partial."""
    import torch

    logits = np.empty((len(loader.dataset), 100), dtype=np.float32)
    features = np.empty((len(loader.dataset), feature_dim), dtype=np.float32)
    labels = np.empty(len(loader.dataset), dtype=np.int64)
    ids = np.empty(len(loader.dataset), dtype=np.int64)
    offset = 0
    model.eval()
    with torch.inference_mode():
        for images, batch_labels, batch_ids in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=bool(use_amp and device.type == 'cuda')):
                feature_map = model.forward_features(images)
                embedding = model.forward_head(feature_map, pre_logits=True)
                batch_logits = model.forward_head(feature_map)
            batch_logits = batch_logits.float().cpu().numpy()
            embedding = embedding.float().cpu().numpy()
            end = offset + len(batch_labels)
            logits[offset:end] = batch_logits
            features[offset:end] = embedding
            labels[offset:end] = batch_labels.numpy()
            ids[offset:end] = batch_ids.numpy()
            offset = end
    if offset != len(loader.dataset):
        raise RuntimeError(f'{description}: extracted {offset} of {len(loader.dataset)} samples')
    result = dict(logits=logits, features=features, labels=labels, ids=ids)
    validate_arrays(result)
    return result


def cached_extract(model, loader, device, cache_path, expected_fingerprint,
                   feature_dim, expected_n, use_amp=True):
    cache_path = Path(cache_path)
    metadata_path = cache_path.with_suffix('.json')
    if cache_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get('fingerprint') == expected_fingerprint:
            result = load_npz(cache_path)
            validate_arrays(result, expected_n)
            print(f"Reusing {cache_path.stem} feature cache ({expected_n:,} samples)", flush=True)
            return result
        print(f"Recomputing stale {cache_path.stem} feature cache", flush=True)
    result = extract_loader(model, loader, device, feature_dim, use_amp, cache_path.stem)
    validate_arrays(result, expected_n)
    save_npz_atomic(cache_path, **result)
    metadata_path.write_text(json.dumps(dict(fingerprint=expected_fingerprint,
                                             n=expected_n, feature_dim=feature_dim), indent=2))
    return result


def calibration_policies(train, calibration, targets=TARGETS, min_accepted=100):
    """Fit centroids on train; temperature and thresholds on disjoint calibration halves."""
    centroids = centroid_fit(train['features'], train['labels'], 100)
    fit_indices, threshold_indices = calibration_partition(calibration['labels'])
    from temperature_scaling import TemperatureScaler

    scaler = TemperatureScaler().fit(calibration['logits'][fit_indices],
                                     calibration['labels'][fit_indices])
    temperature = float(scaler.temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature fitting returned an invalid value')
    cal_scores = score_arrays(calibration['logits'][threshold_indices],
                              calibration['features'][threshold_indices],
                              temperature, centroids)
    correct = calibration['logits'][threshold_indices].argmax(1) == calibration['labels'][threshold_indices]
    policies = {method: [choose_threshold(cal_scores[:, j], correct, target, min_accepted)
                         for target in targets]
                for j, method in enumerate(METHODS)}
    return temperature, centroids, policies, dict(
        temperature_fit_indices=fit_indices.tolist(),
        threshold_fit_indices=threshold_indices.tolist(),
        temperature_fit_count=len(fit_indices), threshold_fit_count=len(threshold_indices),
        temperature=temperature, policies=policies)


def analyze_id(result, split, seed, policies, targets=TARGETS):
    scores = result['scores']
    labels, predictions = result['labels'], result['predictions']
    correct = labels == predictions
    metrics, per_class, curves, coverage_rows = [], [], [], []
    summary, rows, _ = classification_report(labels, predictions, np.ones(len(labels), bool), 100)
    metrics.append(dict(seed=seed, split=split, method='all_predictions', target=np.nan, **summary))
    per_class.extend(dict(seed=seed, split=split, method='all_predictions', target=np.nan, **row)
                     for row in rows)
    for method_index, method in enumerate(METHODS):
        coverage, risk = risk_curve(scores[:, method_index], correct)
        aurc = float(risk.mean())
        for requested in (0.10, 0.25, 0.50, 0.75, 0.90, 1.00):
            position = min(int(np.ceil(requested * len(risk))) - 1, len(risk)-1)
            coverage_rows.append(dict(seed=seed, split=split, method=method,
                                      requested_coverage=requested,
                                      actual_coverage=float(coverage[position]),
                                      risk=float(risk[position]),
                                      accepted_accuracy=1.0-float(risk[position]),
                                      aurc_discrete=aurc))
        # Keep a compact but useful curve for plotting and reporting.
        positions = np.unique(np.r_[0, np.linspace(0, len(risk)-1,
                                                   min(501, len(risk))).astype(int),
                                    len(risk)-1])
        curves.extend(dict(seed=seed, split=split, method=method,
                           coverage=float(coverage[p]), risk=float(risk[p]), aurc_discrete=aurc)
                       for p in positions)
        for policy in policies[method]:
            accepted = accepted_mask(scores[:, method_index], policy)
            summary, rows, _ = classification_report(labels, predictions, accepted, 100)
            base = dict(seed=seed, split=split, method=method, target=policy['target'],
                        threshold=policy['threshold'], calibration_status=policy['status'])
            metrics.append(dict(**base, **summary,
                                target_met=bool(summary['accepted'] and
                                                summary['accepted_accuracy'] >= policy['target'])))
            per_class.extend(dict(**base, **row) for row in rows)
    return metrics, per_class, curves, coverage_rows


def analyze_ood(result, clean, split, seed, policies):
    rows = []
    for index, method in enumerate(METHODS):
        row = dict(seed=seed, split=split, method=method,
                   **ood_metrics(clean['scores'][:, index], result['scores'][:, index]))
        for policy in policies[method]:
            accepted = accepted_mask(result['scores'][:, index], policy)
            suffix = f"target_{policy['target']:.2f}"
            row[f'{suffix}_ood_acceptance'] = float(accepted.mean())
            row[f'{suffix}_ood_rejection'] = float((~accepted).mean())
        rows.append(row)
    return rows


def _torch_components():
    """Import heavyweight runtime dependencies only when inference is requested."""
    import torch
    import timm
    from torch.utils.data import DataLoader, Dataset, Subset
    from torchvision import datasets, transforms
    from torchvision.transforms import InterpolationMode
    from PIL import Image
    from data import split_indices
    return torch, timm, DataLoader, Dataset, Subset, datasets, transforms, InterpolationMode, Image, split_indices


def make_runtime_datasets(data_root, split_seed, corruptions):
    (torch, timm, DataLoader, Dataset, Subset, datasets, transforms,
     InterpolationMode, Image, split_indices) = _torch_components()

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    class Indexed(Dataset):
        def __init__(self, dataset, indices):
            self.dataset, self.indices = dataset, np.asarray(indices, dtype=np.int64)
        def __len__(self):
            return len(self.indices)
        def __getitem__(self, position):
            image, label = self.dataset[int(self.indices[position])]
            return image, int(label), int(self.indices[position])

    train_base = datasets.CIFAR100(data_root, train=True, download=True, transform=transform)
    indices = split_indices(train_base.targets, split_seed)
    test_base = datasets.CIFAR100(data_root, train=False, download=True, transform=transform)
    id_sets = {
        'train': Indexed(train_base, indices['train']),
        'cal': Indexed(train_base, indices['cal']),
        'test_clean': Indexed(test_base, np.arange(len(test_base))),
    }
    class_names = train_base.classes
    shifted = {}
    c_root = Path(data_root) / 'CIFAR-100-C'
    for corruption in corruptions:
        path = c_root / f'{corruption}.npy'
        image_array = np.load(path, mmap_mode='r')
        label_array = np.load(c_root / 'labels.npy')
        if image_array.shape != (50000, 32, 32, 3) or len(label_array) not in (10000, 50000):
            raise ValueError(f'Unexpected CIFAR-100-C shape for {corruption}')

        class Corruption(Dataset):
            def __init__(self, images, labels, severity, transform):
                self.images, self.labels = images, labels
                self.start = (severity-1)*10000
                self.transform = transform
                if len(labels) == 10000:
                    self.labels_for_severity = labels
                else:
                    self.labels_for_severity = labels[self.start:self.start+10000]
            def __len__(self):
                return 10000
            def __getitem__(self, index):
                image = Image.fromarray(self.images[self.start+index].copy())
                return self.transform(image), int(self.labels_for_severity[index]), int(index)

        for severity in range(1, 6):
            shifted[f'test_c_{corruption}_sev{severity}'] = Corruption(
                image_array, label_array, severity, transform)
    svhn_base = datasets.SVHN(root=data_root, split='test', download=True, transform=transform)
    id_sets['test_svhn'] = Indexed(svhn_base, np.arange(len(svhn_base)))
    return id_sets, shifted, class_names, indices


def infer_scores(model, dataset, device, temperature, centroids, batch_size=16, workers=2,
                 use_amp=True, description='infer'):
    torch, _, DataLoader, *_ = _torch_components()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    raw = extract_loader(model, loader, device, centroids.shape[1], use_amp, description)
    return dict(scores=score_arrays(raw['logits'], raw['features'], temperature, centroids),
                predictions=raw['logits'].argmax(1), labels=raw['labels'], ids=raw['ids'])


def dataset_fingerprint(dataset, split, checkpoint_hash, temperature, centroids, use_amp=True):
    """Identify the model and split inputs for reusable inference score caches."""
    digest = hashlib.sha256(np.ascontiguousarray(centroids).view(np.uint8)).hexdigest()
    source = {'type': type(dataset).__name__, 'n': len(dataset), 'split': split,
              'checkpoint': checkpoint_hash, 'temperature': float(temperature),
              'centroids_sha256': digest, 'version': EXTRACTION_VERSION,
              'use_amp': bool(use_amp)}
    images = getattr(dataset, 'images', None)
    if isinstance(images, np.memmap):
        source_path = Path(images.filename)
        stat = source_path.stat()
        source['source_file'] = dict(name=source_path.name, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    wrapped = getattr(dataset, 'dataset', None)
    labels = getattr(dataset, 'labels_for_severity', None)
    if labels is None and wrapped is not None:
        labels = getattr(wrapped, 'labels', getattr(wrapped, 'targets', None))
    if labels is not None:
        label_bytes = np.ascontiguousarray(labels).view(np.uint8)
        source['labels_sha256'] = hashlib.sha256(label_bytes).hexdigest()
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def cached_infer_scores(model, dataset, device, cache_path, fingerprint, temperature,
                        centroids, batch_size, workers, use_amp, description):
    cache_path = Path(cache_path)
    if cache_path.exists():
        result = load_npz(cache_path)
        saved_fingerprint = str(result.pop('fingerprint').item())
        if saved_fingerprint == fingerprint:
            if result['scores'].shape != (len(dataset), len(METHODS)):
                raise ValueError(f'Invalid score cache shape at {cache_path}')
            print(f'Reusing {description} scores ({len(dataset):,} images)', flush=True)
            return result
        print(f'Recomputing stale {description} score cache', flush=True)
    result = infer_scores(model, dataset, device, temperature, centroids,
                          batch_size, workers, use_amp, description)
    result['fingerprint'] = np.asarray(fingerprint)
    save_npz_atomic(cache_path, **result)
    result.pop('fingerprint')
    return result


def run(run_root, data_root, report_root, seeds=(0, 1),
        corruptions=('gaussian_noise', 'motion_blur', 'jpeg_compression'),
        targets=TARGETS, min_accepted=100, batch_size=16, workers=2, use_amp=True):
    """Run ConvNeXt extraction once per seed and baseline reliability evaluation."""
    torch, timm, DataLoader, *_ = _torch_components()
    from data import CORRUPTIONS

    run_root, data_root, report_root = Path(run_root), Path(data_root), Path(report_root)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide distinct seeds')
    if not set(corruptions) <= set(CORRUPTIONS):
        raise ValueError(f'Allowed CIFAR-100-C corruptions: {CORRUPTIONS}')
    report_root.mkdir(parents=True, exist_ok=True)
    tables = {key: [] for key in ('metrics', 'per_class', 'risk_coverage',
                                  'matched_coverage', 'ood_metrics', 'corruption_accuracy')}
    id_datasets, shifted_datasets, class_names, runtime_indices = make_runtime_datasets(data_root, 42, corruptions)
    fingerprints = {}

    for seed in seeds:
        seed_root = run_root / f'seed{seed}'
        checkpoint_path = seed_root / 'best.pt'
        training_manifest = seed_root / 'outputs' / 'manifest.json'
        if not checkpoint_path.is_file() or not training_manifest.is_file():
            raise FileNotFoundError(f'Missing completed ConvNeXt seed artifacts under {seed_root}')
        train_manifest = json.loads(training_manifest.read_text())
        checkpoint_hash = sha256(checkpoint_path)
        if train_manifest.get('checkpoint_sha256') != checkpoint_hash:
            raise ValueError(f'Checkpoint hash does not match the seed {seed} training manifest')
        config = train_manifest['config']
        if int(config['seed']) != int(seed) or int(config['split_seed']) != 42:
            raise ValueError('Seed or split seed differs from the shared ConvNeXt run')
        split_path = seed_root / 'split_indices.npz'
        if not split_path.is_file():
            raise FileNotFoundError(f'Missing saved split IDs: {split_path}')
        with np.load(split_path, allow_pickle=False) as saved_splits:
            for split_name in ('train', 'val', 'cal'):
                if not np.array_equal(saved_splits[split_name], runtime_indices[split_name]):
                    raise ValueError(f'{split_name} IDs differ from the completed training run')
        for left, right in (('train', 'val'), ('train', 'cal'), ('val', 'cal')):
            if np.intersect1d(runtime_indices[left], runtime_indices[right]).size:
                raise ValueError('Development data splits overlap')
        datasets_by_split = id_datasets
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = timm.create_model(config['model_id'], pretrained=False, num_classes=100).to(device)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.eval()
        feature_dim = int(getattr(model, 'head_hidden_size', None) or model.num_features)
        feature_root = seed_root / 'reliability_features'
        feature_root.mkdir(parents=True, exist_ok=True)
        cache_config = dict(seed=seed, split_seed=int(config['split_seed']),
                            model_id=config['model_id'], image_size=224, feature_dim=feature_dim,
                            use_amp=bool(use_amp))
        extracted = {}
        for split, expected_n in (('train', 40000), ('cal', 5000), ('test_clean', 10000)):
            loader = DataLoader(datasets_by_split[split], batch_size=batch_size, shuffle=False,
                                num_workers=workers, pin_memory=device.type == 'cuda')
            fingerprint = split_fingerprint(checkpoint_hash, split, cache_config)
            extracted[split] = cached_extract(model, loader, device,
                                               feature_root / f'{split}.npz', fingerprint,
                                               feature_dim, expected_n, use_amp)
            expected_ids = (runtime_indices['train'] if split == 'train' else
                            runtime_indices['cal'] if split == 'cal' else np.arange(expected_n))
            if not np.array_equal(extracted[split]['ids'], expected_ids):
                raise ValueError(f'{split} IDs differ from the saved split policy')
            if split in ('cal', 'test_clean'):
                prior = seed_root / 'outputs'
                for key in ('labels', 'ids'):
                    saved = np.load(prior / f'{split}_{key}.npy')
                    if not np.array_equal(saved, extracted[split][key]):
                        raise ValueError(f'{split} {key} do not match the completed accuracy run')
                saved_logits = np.load(prior / f'{split}_logits.npy')
                if not np.array_equal(saved_logits.argmax(1), extracted[split]['logits'].argmax(1)):
                    raise ValueError(f'{split} predictions differ from the completed accuracy run')
        temperature, centroids, policies, policy_manifest = calibration_policies(
            extracted['train'], extracted['cal'], targets, min_accepted)
        seed_report = report_root / f'seed{seed}'
        seed_report.mkdir(parents=True, exist_ok=True)
        (seed_report / 'calibration.json').write_text(json.dumps(policy_manifest, indent=2))
        np.save(seed_report / 'train_class_centroids.npy', centroids)

        clean = dict(scores=score_arrays(extracted['test_clean']['logits'],
                                         extracted['test_clean']['features'], temperature, centroids),
                     predictions=extracted['test_clean']['logits'].argmax(1),
                     labels=extracted['test_clean']['labels'], ids=extracted['test_clean']['ids'])
        clean_metrics, class_rows, curves, matched = analyze_id(clean, 'test_clean', seed, policies, targets)
        tables['metrics'].extend(clean_metrics)
        tables['per_class'].extend(dict(class_name=class_names[row['class_id']], **row)
                                   for row in class_rows)
        tables['risk_coverage'].extend(curves)
        tables['matched_coverage'].extend(matched)
        np.save(seed_report / 'test_clean_confusion_matrix.npy',
                classification_report(clean['labels'], clean['predictions'],
                                      np.ones(len(clean['labels']), bool), 100)[2])
        for method_index, method in enumerate(METHODS):
            probs = softmax(extracted['test_clean']['logits'])
            if method == 'temperature':
                probs = softmax(extracted['test_clean']['logits'] / temperature)
            if method in ('msp', 'temperature'):
                confidence = probs.max(1)
                tables.setdefault('calibration_metrics', []).append(dict(
                    seed=seed, split='test_clean', method=method,
                    ece_15_bins=expected_calibration_error(confidence, clean['labels'] == clean['predictions'], 15)))

        # Re-infer (or reuse) one shifted/OOD split at a time; only compact scores are saved.
        score_cache = seed_report / 'score_cache'
        score_cache.mkdir(parents=True, exist_ok=True)
        all_eval = [('test_svhn', datasets_by_split['test_svhn'])] + list(shifted_datasets.items())
        for name, dataset in all_eval:
            result = cached_infer_scores(
                model, dataset, device, score_cache / f'{name}.npz',
                dataset_fingerprint(dataset, name, checkpoint_hash, temperature, centroids,
                                    use_amp=use_amp),
                temperature, centroids, batch_size, workers, use_amp, name)
            if name.startswith('test_c_'):
                if not np.array_equal(result['labels'], clean['labels']):
                    raise ValueError(f'{name}: labels/order differ from clean test')
                rows, cls_rows, curve_rows, matched_rows = analyze_id(result, name, seed, policies, targets)
                tables['metrics'].extend(rows)
                tables['per_class'].extend(dict(class_name=class_names[row['class_id']], **row)
                                           for row in cls_rows)
                tables['risk_coverage'].extend(curve_rows)
                tables['matched_coverage'].extend(matched_rows)
                accuracy = float(np.mean(result['predictions'] == result['labels']))
                tables['corruption_accuracy'].append(dict(seed=seed, split=name,
                                                          corruption=name[7:name.rfind('_sev')],
                                                          severity=int(name.rsplit('sev', 1)[1]),
                                                          n=len(result['labels']), accuracy=accuracy))
            else:
                tables['ood_metrics'].extend(analyze_ood(result, clean, name, seed, policies))
            print(f'seed {seed}: evaluated {name}', flush=True)

        clean_acc = float(np.mean(clean['labels'] == clean['predictions']))
        fingerprints[str(seed)] = dict(checkpoint_sha256=checkpoint_hash,
                                       clean_accuracy=clean_acc, temperature=temperature,
                                       feature_dim=feature_dim, policies=policies)
        print(f'seed {seed}: clean test accuracy={clean_acc:.4f}; temperature={temperature:.5g}', flush=True)

    report_root.mkdir(parents=True, exist_ok=True)
    for table_name, rows in tables.items():
        import pandas as pd
        pd.DataFrame(rows).to_csv(report_root / f'{table_name}.csv', index=False)
    if tables['metrics']:
        import pandas as pd
        metrics = pd.DataFrame(tables['metrics'])
        if 'accepted_accuracy' in metrics:
            cols = [c for c in ('accepted_accuracy', 'coverage', 'micro_recall', 'macro_recall')
                    if c in metrics]
            metrics.groupby(['split', 'method', 'target'], dropna=False)[cols].agg(['mean', 'std', 'count']).to_csv(
                report_root / 'summary_by_seed.csv')
    manifest = dict(seeds=list(seeds), corruptions=list(corruptions), targets=list(targets),
                    min_accepted=min_accepted, methods=list(METHODS),
                    pretraining='ImageNet-22k; pretraining-set overlap cannot be ruled out',
                    results=fingerprints, calibration='temperature and thresholds use disjoint classwise halves of CIFAR-100 calibration split',
                    aurc='mean prefix risk after descending reliability score; ties use expected within-tie ordering')
    (report_root / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(f'Wrote reliability reports to {report_root}', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_root', required=True, help='Drive folder containing seed0/, seed1/, ...')
    parser.add_argument('--data_root', default='data', help='CIFAR-100, CIFAR-100-C, and SVHN data root')
    parser.add_argument('--report_root', required=True, help='Persistent output folder')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--corruptions', nargs='*', default=['gaussian_noise', 'motion_blur', 'jpeg_compression'])
    parser.add_argument('--targets', nargs='+', type=float, default=[0.90, 0.95])
    parser.add_argument('--min_accepted', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--no_amp', action='store_true')
    args = parser.parse_args()
    run(args.run_root, args.data_root, args.report_root, args.seeds, args.corruptions,
        args.targets, args.min_accepted, args.batch_size, args.workers, not args.no_amp)


if __name__ == '__main__':
    main()
