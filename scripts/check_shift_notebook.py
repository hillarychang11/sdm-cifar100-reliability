"""Execute report cells on synthetic two-seed data; never publish these as results."""
import ast
import json
import os
import sys
import tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'sdm-plot-config'))
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nbformat
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tests'))
from test_shift_evaluation import fixture
from shift_evaluation import run
from shift_data import ALL_CORRUPTIONS,STANDARD_CORRUPTIONS,EXTRA_CORRUPTIONS
nb=nbformat.read(ROOT/'notebooks'/'phase2_shift_colab.ipynb',as_version=4);nbformat.validate(nb)
for cell in nb.cells:
    if cell.cell_type=='code':
        tree=ast.parse('\n'.join(l for l in cell.source.splitlines() if not l.startswith('%')))
        if cell.source.startswith('MODULES = '):
            for name,source in ast.literal_eval(tree.body[0].value).items():
                assert source==(ROOT/'src'/name).read_text(),name
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/'input';report=Path(tmp)/'report'
    corruptions=['gaussian_noise','motion_blur','jpeg_compression']
    for seed in [0,1]:
        folder=fixture(root,seed);out=folder/'outputs'
        manifest=json.loads((out/'manifest.json').read_text())
        for c in corruptions:
            for sev in range(1,6):
                name=f'test_c_{c}_sev{sev}'
                if name not in manifest['splits']:
                    for key in ('logits','features','labels','ids'):
                        os.link(out/f'test_clean_{key}.npy',out/f'{name}_{key}.npy')
                    manifest['splits'][name]={'n':10000}
        (out/'manifest.json').write_text(json.dumps(manifest))
    run(root,report,seeds=[0,1],corruptions=corruptions,workers=0)
    context=dict(REPORT_ROOT=report,SEEDS=[0,1],CORRUPTIONS=corruptions,INCLUDE_FASHION=False,
                 MODE='existing',np=np,pd=pd,plt=plt,json=json,display=lambda *args:None,
                 STANDARD_CORRUPTIONS=STANDARD_CORRUPTIONS,EXTRA_CORRUPTIONS=EXTRA_CORRUPTIONS,
                 ALL_CORRUPTIONS=ALL_CORRUPTIONS)
    active=False
    for i,cell in enumerate(nb.cells):
        if cell.cell_type=='markdown' and cell.source.startswith('## 6.'):
            active=True
        if active and cell.cell_type=='code':
            print('Executing report cell',i,flush=True)
            exec(compile(cell.source,f'cell-{i}','exec'),context)
    assert (report/'TEAM_SUMMARY.md').exists()
    figures = list((report/'figures').glob('*.png'))

    assert len(figures) == 6
    assert (report/'figures'/'clean_reliability_diagrams.png').exists()
    print('All reporting cells executed on synthetic two-seed inputs. No synthetic results published.')
