"""Evaluate saved Phase 1 backbones without retraining, preserving original artifacts.

Missing shift splits are inferred once and cached as compact scores/predictions.
Completed splits survive Colab resets. No SDM results are fabricated or relabeled.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import torch
import torchvision
from tqdm.auto import tqdm
from baselines import maximum_softmax_probability, predictive_entropy, softmax
from temperature_scaling import TemperatureScaler
from reliability import (centroid_fit, centroid_score, choose_threshold, accepted_mask,
                         classification_report, risk_curve, ood_metrics)
from data import CIFAR100C, make_loader, svhn_dataset
from model import build_model
from shift_data import ALL_CORRUPTIONS, STANDARD_CORRUPTIONS, fashion_dataset

METHODS = ('msp', 'negative_entropy', 'temperature', 'centroid_distance')
VERSION = 1


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def load_arrays(folder, split):
    return {k: np.load(Path(folder)/f'{split}_{k}.npy', mmap_mode='r')
            for k in ('logits', 'features', 'labels', 'ids')}


def validate_arrays(arrays, n, classes=100):
    shapes = dict(logits=(n,classes), features=(n,512), labels=(n,), ids=(n,))
    for key, shape in shapes.items():
        a = arrays[key]
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Invalid {key}: expected finite array {shape}, got {a.shape}')
    for key in ('labels','ids'):
        if not np.issubdtype(arrays[key].dtype, np.integer):
            raise ValueError(f'{key} must be integer')
    if len(np.unique(arrays['ids'])) != n:
        raise ValueError('Duplicate sample IDs')


def calibration_partition(labels, seed=31415):
    """Fixed half per class for temperature, other half for acceptance thresholds."""
    rng = np.random.default_rng(seed)
    fit, policy = [], []
    for cls in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == cls))
        if len(idx) < 2:
            raise ValueError('Need at least two calibration examples per class')
        fit.extend(idx[:len(idx)//2]); policy.extend(idx[len(idx)//2:])
    return np.sort(fit), np.sort(policy)


def score_arrays(logits, features, temperature, centroids):
    scores = np.column_stack([maximum_softmax_probability(logits), -predictive_entropy(logits),
                              softmax(np.asarray(logits, dtype=float)/temperature).max(1),
                              centroid_score(features, centroids)])
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite reliability score')
    return scores


def validate_cache(cache, fingerprint, n):
    if str(cache['fingerprint']) != fingerprint:
        raise ValueError('Score cache provenance changed; use a new report directory')
    if cache['scores'].shape != (n,len(METHODS)) or not np.isfinite(cache['scores']).all():
        raise ValueError('Invalid cached scores')
    for key in ('predictions','labels','ids'):
        if cache[key].shape != (n,):
            raise ValueError('Invalid cached sample metadata')
    if len(np.unique(cache['ids'])) != n:
        raise ValueError('Duplicate cached IDs')


def cached_scores(path, fingerprint, n, producer):
    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            result = {k:saved[k] for k in saved.files}
        validate_cache(result, fingerprint, n)
        print(f'Reusing {path.stem} ({n:,} images)', flush=True)
        return result
    result = producer()
    result['fingerprint'] = np.asarray(fingerprint)
    validate_cache(result, fingerprint, n)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **result)
    tmp.replace(path)
    return result


def from_arrays(arrays, temperature, centroids):
    chunks = []
    for start in range(0, len(arrays['labels']), 1024):
        chunks.append(score_arrays(arrays['logits'][start:start+1024],
                                   arrays['features'][start:start+1024], temperature, centroids))
    return dict(scores=np.concatenate(chunks), predictions=arrays['logits'].argmax(1),
                labels=np.asarray(arrays['labels']), ids=np.asarray(arrays['ids']))


@torch.inference_mode()
def infer(model, dataset, device, temperature, centroids, batch_size, workers, name):
    scores, predictions, labels = [], [], []
    for x,y in tqdm(make_loader(dataset,batch_size,workers), desc=name):
        logits, features = model(x.to(device), return_features=True)
        logits, features = logits.cpu().numpy(), features.cpu().numpy()
        scores.append(score_arrays(logits,features,temperature,centroids))
        predictions.append(logits.argmax(1)); labels.append(y.numpy())
    return dict(scores=np.concatenate(scores), predictions=np.concatenate(predictions),
                labels=np.concatenate(labels), ids=np.arange(len(dataset)))


def analyze_split(result, split, seed, policies, num_classes=100, is_ood=False, clean=None):
    selection, per_class, curves, roc_rows, matrices, ranked = [], [], [], [], {}, []
    if not is_ood:
        summary, rows, matrix = classification_report(result['labels'],result['predictions'],
                                                      np.ones(len(result['labels']),bool),num_classes)
        selection.append(dict(seed=seed,split=split,method='all_predictions',target=0.,**summary))
        per_class.extend(dict(seed=seed,split=split,method='all_predictions',target=0.,**r) for r in rows)
        matrices['all_predictions'] = matrix
    for j,method in enumerate(METHODS):
        score = result['scores'][:,j]
        if not is_ood:
            coverage, risk = risk_curve(score,result['labels']==result['predictions'])
            auc = float(risk.mean())
            for requested in (.1,.25,.5,.75,.9,1.):
                index = int(np.ceil(requested*len(risk)))-1
                ranked.append(dict(seed=seed,split=split,method=method,requested_coverage=requested,
                                   coverage=float(coverage[index]),risk=float(risk[index]),
                                   accepted_accuracy=1-float(risk[index]),aurc_discrete=auc))
            sample = np.unique(np.r_[0, np.linspace(0,len(risk)-1,min(501,len(risk))).astype(int),len(risk)-1])
            curves.extend(dict(seed=seed,split=split,method=method,coverage=float(coverage[i]),risk=float(risk[i]),
                               aurc_discrete=auc) for i in sample)
        else:
            roc_rows.append(dict(seed=seed,split=split,method=method,
                                 **ood_metrics(clean['scores'][:,j],score)))
        for policy in policies[method]:
            accepted = accepted_mask(score,policy)
            base = dict(seed=seed,split=split,method=method,target=policy['target'],
                        threshold=policy['threshold'],calibration_status=policy['status'])
            if is_ood:
                selection.append(dict(**base,n=len(score),accepted=int(accepted.sum()),
                                      ood_acceptance=float(accepted.mean()),ood_rejection=float((~accepted).mean())))
            else:
                summary, rows, matrix = classification_report(result['labels'],result['predictions'],accepted,num_classes)
                selection.append(dict(**base,**summary,target_met=bool(summary['accepted'] and summary['accepted_accuracy']>=policy['target'])))
                per_class.extend(dict(**base,**r) for r in rows)
                matrices[f'{method}_{policy["target"]:.2f}'] = matrix
    return selection, per_class, curves, roc_rows, matrices, ranked


def run(run_root, report_root, seeds=(0,1), corruptions=(), include_fashion=False,
        data_root='data', targets=(.9,.95), min_accepted=100, workers=2, batch_size=256):
    run_root, report_root = Path(run_root), Path(report_root)
    report_root.mkdir(parents=True,exist_ok=True)
    corruptions = tuple(corruptions)
    if not set(corruptions) <= set(ALL_CORRUPTIONS):
        raise ValueError('Unknown corruption name')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide distinct seed IDs')
    fingerprint_config = dict(version=VERSION,targets=list(targets),min_accepted=min_accepted,
                              calibration_partition_seed=31415,methods=list(METHODS),
                              sources={name:file_hash(Path(__file__).with_name(name)) for name in
                                       ('shift_evaluation.py','reliability.py','shift_data.py','data.py','model.py','baselines.py','temperature_scaling.py')},
                              numpy=np.__version__,torch=str(torch.__version__),torchvision=str(torchvision.__version__))
    # Output completion marker is invalidated before work starts, never the Phase 1 manifest.
    (report_root/'complete.json').unlink(missing_ok=True)
    tables = dict(selection=[],per_class=[],curves=[],ood=[],ranked=[])
    for seed in seeds:
        start_time = time.time()
        seed_root = run_root/f'seed{seed}'
        original = seed_root/'outputs'
        manifest = json.loads((original/'manifest.json').read_text())
        checkpoint_hash = file_hash(seed_root/'best.pt')
        if checkpoint_hash != manifest['checkpoint_sha256'] or manifest['config']['seed'] != seed:
            raise ValueError('Phase 1 checkpoint/manifest mismatch')
        split_ids = np.load(seed_root/'split_indices.npz')
        for a,b in [('train','cal'),('train','val'),('val','cal')]:
            if np.intersect1d(split_ids[a],split_ids[b]).size:
                raise ValueError('Development splits overlap')
        train_arrays, cal_arrays = load_arrays(original,'train'), load_arrays(original,'cal')
        for name,arr,n in [('train',train_arrays,40000),('cal',cal_arrays,5000)]:
            validate_arrays(arr,n)
            if not np.array_equal(arr['ids'],split_ids[name]):
                raise ValueError(f'{name} sample IDs mismatch')
            if np.any(arr['labels']<0) or np.any(arr['labels']>=100):
                raise ValueError('Invalid CIFAR labels')
        provenance = dict(**fingerprint_config,checkpoint_sha256=checkpoint_hash,
                          phase1_manifest_sha256=file_hash(original/'manifest.json'),
                          input_hashes={f'{s}_{k}':file_hash(original/f'{s}_{k}.npy')
                                        for s in ('train','cal') for k in ('features','logits','labels','ids')})
        fingerprint = hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
        out = report_root/f'seed{seed}'
        out.mkdir(exist_ok=True)
        cache_dir = out/'score_cache'; cache_dir.mkdir(exist_ok=True)
        policy_path = out/'policies.json'
        centroids = centroid_fit(train_arrays['features'],train_arrays['labels'],100)
        fit_idx, threshold_idx = calibration_partition(cal_arrays['labels'])
        if policy_path.exists():
            fitted = json.loads(policy_path.read_text())
            if fitted['fingerprint'] != fingerprint:
                raise ValueError('Calibration/source/environment changed; choose a new REPORT_NAME')
            temperature, policies = fitted['temperature'],fitted['policies']
        else:
            scaler = TemperatureScaler().fit(np.array(cal_arrays['logits'][fit_idx]),np.array(cal_arrays['labels'][fit_idx]))
            temperature = scaler.temperature
            if not np.isfinite(temperature) or temperature<=0:
                raise ValueError('Temperature fitting failed')
            scores = score_arrays(cal_arrays['logits'][threshold_idx],cal_arrays['features'][threshold_idx],temperature,centroids)
            correct = cal_arrays['logits'][threshold_idx].argmax(1)==cal_arrays['labels'][threshold_idx]
            policies = {method:[choose_threshold(scores[:,j],correct,target,min_accepted) for target in targets]
                        for j,method in enumerate(METHODS)}
            fitted = dict(fingerprint=fingerprint,provenance=provenance,temperature=temperature,policies=policies,
                          temperature_fit_ids=cal_arrays['ids'][fit_idx].tolist(),threshold_fit_ids=cal_arrays['ids'][threshold_idx].tolist())
            write_json(policy_path,fitted)
        np.save(out/'centroids.npy',centroids)
        del train_arrays,cal_arrays
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = None
        def obtain(split,n,producer):
            def produce():
                nonlocal model
                # Reuse only complete Phase 1 splits listed in its original manifest.
                if split in manifest['splits']:
                    arr = load_arrays(original,split); validate_arrays(arr,n)
                    return from_arrays(arr,temperature,centroids)
                if producer is None:
                    raise ValueError(f'Missing required Phase 1 split {split}')
                if model is None:
                    ck = torch.load(seed_root/'best.pt',map_location='cpu',weights_only=False)
                    model = build_model().to(device).eval()
                    model.load_state_dict(ck['model_state_dict'])
                dataset = producer()
                if len(dataset)!=n:
                    raise ValueError('Unexpected dataset length')
                return infer(model,dataset,device,temperature,centroids,batch_size,workers,split)
            cache = cached_scores(cache_dir/f'{split}.npz',fingerprint,n,produce)
            if not np.array_equal(cache['ids'],np.arange(n)):
                raise ValueError('Evaluation IDs must be in original dataset order')
            return cache
        clean = obtain('test_clean',10000,None)
        tasks = [('test_clean',10000,None,False),('test_svhn',26032,lambda:svhn_dataset(data_root),True)]
        if include_fashion:
            tasks.append(('test_fashion_mnist',10000,lambda:fashion_dataset(data_root),True))
        tasks += [(f'test_c_{c}_sev{s}',10000,lambda c=c,s=s:CIFAR100C(data_root,c,s),False)
                  for c in corruptions for s in range(1,6)]
        seed_tables = {k:[] for k in tables}
        matrix_dir = out/'confusion';matrix_dir.mkdir(exist_ok=True)
        for split,n,producer,is_ood in tasks:
            result = clean if split=='test_clean' else obtain(split,n,producer)
            if not is_ood and not np.array_equal(result['labels'],clean['labels']):
                raise ValueError('Corrupted labels do not align with clean test labels')
            selection,per_class,curves,ood,matrices,ranked = analyze_split(result,split,seed,policies,is_ood=is_ood,clean=clean)
            for key,rows in zip(tables,(selection,per_class,curves,ood,ranked)):
                seed_tables[key].extend(rows)
            if matrices:
                np.savez_compressed(matrix_dir/f'{split}.npz',**matrices)
            print(f'seed {seed}: finished {split}',flush=True)
        for key,rows in seed_tables.items():
            tables[key].extend(rows)
            pd.DataFrame(rows).to_csv(out/f'{key}.csv',index=False)
        write_json(out/'complete.json',dict(fingerprint=fingerprint,splits=[x[0] for x in tasks],seconds=time.time()-start_time))
    for key,rows in tables.items():
        pd.DataFrame(rows).to_csv(report_root/f'{key}.csv',index=False)
    selections = pd.DataFrame(tables['selection'])
    for column in ('accepted_accuracy','coverage','micro_recall','macro_recall','ood_rejection'):
        if column not in selections:
            selections[column] = np.nan
    aggregate = selections.groupby(['split','method','target'])[['accepted_accuracy','coverage','micro_recall','macro_recall','ood_rejection']].agg(['mean','std','count'])
    aggregate.columns = ['_'.join(c) for c in aggregate.columns]
    aggregate.to_csv(report_root/'summary_by_seed.csv')
    roc = pd.DataFrame(tables['ood'])
    roc.groupby(['split','method'])[['auroc_id_positive','fpr95_ood_acceptance']].agg(['mean','std']).to_csv(report_root/'ood_summary.csv')
    write_json(report_root/'complete.json',dict(seeds=list(seeds),corruptions=list(corruptions),
               standard_corruptions=[c for c in corruptions if c in STANDARD_CORRUPTIONS],
               extra_corruptions=[c for c in corruptions if c not in STANDARD_CORRUPTIONS],
               include_fashion=include_fashion,config=fingerprint_config,python=platform.python_version()))
    print('Evaluation complete:',report_root,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run_root',required=True);p.add_argument('--report_root',required=True)
    p.add_argument('--data_root',default='data');p.add_argument('--seeds',nargs='+',type=int,default=[0,1])
    p.add_argument('--corruptions',nargs='*',default=[]);p.add_argument('--include_fashion',action='store_true')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--batch_size',type=int,default=256)
    p.add_argument('--targets',nargs='+',type=float,default=[.9,.95]);p.add_argument('--min_accepted',type=int,default=100)
    run(**vars(p.parse_args()))
