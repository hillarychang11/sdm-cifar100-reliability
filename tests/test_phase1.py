"""Synthetic checks: no dataset downloads and no long training jobs."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.data import TensorDataset
import data
import train
from model import build_model
from extract_features import save_split


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(3, 100)
    def forward(self, x, return_features=False):
        logits = self.fc(x.mean((2, 3)))
        return (logits, torch.zeros(len(x), 512, device=x.device)) if return_features else logits


class Phase1Tests(unittest.TestCase):
    def test_disjoint_balanced_repeatable_splits(self):
        labels = np.repeat(np.arange(100), 500)
        splits = data.split_indices(labels)
        self.assertEqual(len(np.unique(np.concatenate(list(splits.values())))), 50000)
        for name, n in [('train',400), ('val',50), ('cal',50)]:
            np.testing.assert_array_equal(np.bincount(labels[splits[name]]), np.full(100,n))
            np.testing.assert_array_equal(splits[name], data.split_indices(labels)[name])
        self.assertFalse(np.array_equal(splits['train'], data.split_indices(labels,43)['train']))

    def test_corruption_severity_and_shared_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'CIFAR-100-C'
            root.mkdir()
            images = np.lib.format.open_memmap(root/'gaussian_noise.npy', mode='w+', dtype='uint8', shape=(50000,32,32,3))
            for severity in range(1,6):
                images[(severity-1)*10000] = severity*10
            images.flush()
            labels = np.tile(np.arange(100),100)
            for label_array in (labels, np.tile(labels,5)):
                np.save(root/'labels.npy', label_array)
                for severity in range(1,6):
                    ds = data.CIFAR100C(tmp,'gaussian_noise',severity)
                    self.assertEqual(len(ds),10000)
                    x,y = ds[0]
                    self.assertEqual(y,0)
                    self.assertAlmostEqual(float(x[0,0,0]), (severity*10/255-data.MEAN[0])/data.STD[0], places=5)
                    np.testing.assert_array_equal(ds.labels,labels)
            with self.assertRaises(ValueError):
                data.CIFAR100C(tmp,'gaussian_noise',0)

    def test_model_shapes(self):
        model = build_model().eval()
        with torch.no_grad():
            logits, features = model(torch.zeros(2,3,32,32), return_features=True)
        self.assertEqual(tuple(logits.shape), (2,100))
        self.assertEqual(tuple(features.shape), (2,512))

    def test_extraction_preserves_tail_order_and_ood_semantics(self):
        ds = TensorDataset(torch.rand(7,3,32,32), torch.arange(7))
        with tempfile.TemporaryDirectory() as tmp:
            model = TinyModel()
            result = save_split(model, ds, 'test_svhn', tmp, 'cpu', np.arange(7), batch_size=3, workers=0)
            self.assertIsNone(result['accuracy'])
            first = np.load(Path(tmp)/'test_svhn_logits.npy').copy()
            save_split(model, ds, 'test_svhn', tmp, 'cpu', np.arange(7), batch_size=3, workers=0)
            np.testing.assert_array_equal(first, np.load(Path(tmp)/'test_svhn_logits.npy'))
            np.testing.assert_array_equal(np.arange(7), np.load(Path(tmp)/'test_svhn_labels.npy'))

    def test_epoch_resume_matches_uninterrupted_training(self):
        # Simulate an interruption immediately after epoch one's checkpoint is safely written.
        ds = TensorDataset(torch.arange(7*3*4*4).reshape(7,3,4,4).float()/100, torch.arange(7))
        fake_splits = ({'train':ds, 'val':ds}, {'train':np.arange(7), 'val':np.arange(7,14), 'cal':np.arange(14,21)})
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, 'cifar_datasets', return_value=fake_splits), patch.object(train, 'build_model', TinyModel), patch('torch.cuda.is_available', return_value=False):
            full = train.train(run_dir=Path(tmp)/'full', epochs=2, workers=0, batch_size=3)
            real_save = train.atomic_save
            def interrupt(state, path):
                real_save(state,path)
                if path.name == 'last.pt' and state['epoch'] == 0:
                    raise RuntimeError('simulated disconnect')
            with patch.object(train, 'atomic_save', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'simulated disconnect'):
                    train.train(run_dir=Path(tmp)/'resume', epochs=2, workers=0, batch_size=3)
            resumed = train.train(run_dir=Path(tmp)/'resume', epochs=2, workers=0, batch_size=3)
            a = torch.load(full.parent/'last.pt', weights_only=False)
            b = torch.load(resumed.parent/'last.pt', weights_only=False)
            for key in a['model_state_dict']:
                torch.testing.assert_close(a['model_state_dict'][key], b['model_state_dict'][key], rtol=0, atol=0)
            self.assertEqual(len(b['history']), 2)


if __name__ == '__main__':
    unittest.main()
