"""Synthetic integration: validates the complete reporting path without downloads."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset
import shift_evaluation as se


class TinyModel(torch.nn.Module):
    def forward(self,x,return_features=False):
        means=x.mean((2,3))
        features=torch.zeros(len(x),512)
        features[:,:3]=means
        logits=torch.zeros(len(x),100)
        logits[:,:3]=means
        return (logits,features) if return_features else logits


def fixture(root,seed=0):
    folder=Path(root)/f'seed{seed}';out=folder/'outputs';out.mkdir(parents=True)
    (folder/'best.pt').write_bytes(b'synthetic checkpoint - never loaded for cached array evaluation')
    ids=dict(train=np.arange(40000),cal=np.arange(40000,45000),val=np.arange(45000,50000))
    np.savez(folder/'split_indices.npz',**ids)
    sizes=dict(train=40000,cal=5000,test_clean=10000,test_svhn=26032,test_c_gaussian_noise_sev1=10000)
    for split,n in sizes.items():
        labels=np.arange(n)%100
        logits=np.zeros((n,100),dtype=np.float32)
        logits[np.arange(n),labels]=4
        # Classes 80..99 are deliberately wrong. Score thresholds can select the easy classes.
        bad=labels>=80
        logits[bad]=0
        logits[np.flatnonzero(bad),(labels[bad]+1)%100]=2
        features=np.lib.format.open_memmap(out/f'{split}_features.npy',mode='w+',dtype='float32',shape=(n,512))
        features[np.arange(n),labels]=1
        features.flush();del features
        for key,values in [('logits',logits),('labels',labels),('ids',ids.get(split,np.arange(n)))]:
            np.save(out/f'{split}_{key}.npy',values)
    manifest=dict(config=dict(seed=seed),checkpoint_sha256=se.file_hash(folder/'best.pt'),splits={k:dict(n=v) for k,v in sizes.items()})
    (out/'manifest.json').write_text(json.dumps(manifest))
    return folder


class ShiftEvaluationTests(unittest.TestCase):
    def test_calibration_fitting_and_policy_sets_are_disjoint_and_balanced(self):
        labels=np.repeat(np.arange(100),50)
        fit,policy=se.calibration_partition(labels)
        self.assertEqual(len(fit),2500);self.assertEqual(len(policy),2500)
        self.assertEqual(len(np.intersect1d(fit,policy)),0)
        np.testing.assert_array_equal(np.bincount(labels[fit]),np.full(100,25))

    def test_cache_reuses_only_matching_provenance(self):
        result=dict(scores=np.zeros((3,4)),predictions=np.zeros(3,dtype=int),labels=np.zeros(3,dtype=int),ids=np.arange(3))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'scores.npz'
            se.cached_scores(path,'abc',3,lambda:result)
            with patch.object(se,'infer',side_effect=AssertionError('Should not infer')):
                cached=se.cached_scores(path,'abc',3,lambda:se.infer())
            self.assertEqual(cached['scores'].shape,(3,4))
            with self.assertRaisesRegex(ValueError,'provenance'):
                se.cached_scores(path,'different',3,lambda:result)

    def test_inference_keeps_partial_batch_and_label_order(self):
        torch.manual_seed(0)
        ds=TensorDataset(torch.rand(7,3,4,4),torch.arange(7))
        result=se.infer(TinyModel(),ds,'cpu',1.,np.zeros((100,512)),3,0,'synthetic')
        self.assertEqual(result['scores'].shape,(7,4))
        np.testing.assert_array_equal(result['labels'],np.arange(7))
        self.assertTrue(np.isfinite(result['scores']).all())

    def test_full_cached_pipeline_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'inputs';report=Path(tmp)/'reports'
            fixture(root)
            se.run(root,report,seeds=[0],workers=0)
            summary=pd.read_csv(report/'selection.csv')
            self.assertEqual(set(summary.split),{'test_clean','test_svhn'})
            self.assertTrue(summary.loc[summary.split=='test_svhn','accepted_accuracy'].isna().all())
            self.assertTrue(summary.loc[summary.split=='test_svhn','ood_rejection'].notna().all())
            clean=summary[(summary.split=='test_clean')&(summary.method=='msp')]
            np.testing.assert_allclose(clean.accepted_accuracy,1.)
            np.testing.assert_allclose(clean.coverage,.8)
            self.assertTrue((report/'complete.json').exists())
            cache=report/'seed0'/'score_cache'/'test_clean.npz'
            before=cache.stat().st_mtime_ns
            with patch.object(se.TemperatureScaler,'fit',side_effect=AssertionError('Should reuse policies')):
                se.run(root,report,seeds=[0],workers=0)
            self.assertEqual(before,cache.stat().st_mtime_ns)
            self.assertTrue((root/'seed0'/'outputs'/'manifest.json').exists())
            # Expansion reuses old scores and infers only the new OOD dataset.
            fashion=TensorDataset(torch.zeros(10000,3,4,4),torch.full((10000,),9))
            with patch.object(se,'fashion_dataset',return_value=fashion), patch.object(se,'build_model',TinyModel), patch.object(se.torch,'load',return_value={'model_state_dict':{}}):
                se.run(root,report,seeds=[0],workers=0,include_fashion=True)
            expanded=pd.read_csv(report/'selection.csv')
            self.assertIn('test_fashion_mnist',set(expanded.split))
            self.assertTrue(expanded.loc[expanded.split=='test_fashion_mnist','accepted_accuracy'].isna().all())
            self.assertEqual(before,cache.stat().st_mtime_ns)


if __name__=='__main__':unittest.main()
