"""Build the self-contained Phase 2 baseline corruption/OOD Colab notebook."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(source):cells.append(dict(cell_type='markdown',metadata={},source=source.strip()+'\n'))
def code(source):cells.append(dict(cell_type='code',metadata={},source=source.strip()+'\n',execution_count=None,outputs=[]))

md('# ResNet corruption and OOD evaluation')
code('''%pip -q install numpy scipy pandas matplotlib tqdm
import os
os.environ['MPLCONFIGDIR'] = '/content/matplotlib_cache'
from pathlib import Path
import sys, json, subprocess, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torchvision
from IPython.display import display
print('PyTorch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (existing mode works without GPU)')''')
md('## Configuration')
code('''from google.colab import drive
drive.mount('/content/drive')
MODE = 'existing'  # 'existing' first; then 'expanded'
SEEDS = [0, 1]
RUN_ROOT = Path('/content/drive/MyDrive/sdm_cifar100/phase1_full')
REPORT_NAME = 'phase2_baselines_v2'
REPORT_ROOT = RUN_ROOT.parent / REPORT_NAME
DATA_ROOT = Path('/content/sdm_data')
TARGETS = [0.90, 0.95]
MIN_CALIBRATION_ACCEPTED = 100
BATCH_SIZE = 256
WORKERS = 2
SOURCE = Path('/content/sdm_phase2_source')
SOURCE.mkdir(exist_ok=True)
REPORT_ROOT.mkdir(parents=True,exist_ok=True)
if str(SOURCE) not in sys.path:
    sys.path.insert(0,str(SOURCE))
assert MODE in ('existing','expanded')
assert len(SEEDS) >= 2, 'Use both backbone seeds for the planned comparison.'
drive_root = Path('/content/drive/MyDrive')
def has_phase1_layout(candidate):
    return all((candidate/f'seed{s}'/'best.pt').exists() and
               (candidate/f'seed{s}'/'outputs'/'manifest.json').exists()
               for s in SEEDS)

# If the configured folder moved, accept a unique two-seed run at common
# Drive depths. Never guess between experiments or silently use legacy files.
if not has_phase1_layout(RUN_ROOT):
    candidates = {p.parent.parent for pattern in ('*/seed0/best.pt', '*/*/seed0/best.pt')
                  for p in drive_root.glob(pattern)}
    matches = sorted((p for p in candidates if has_phase1_layout(p)), key=str)
    if len(matches) == 1:
        RUN_ROOT = matches[0]
        REPORT_ROOT = RUN_ROOT.parent / REPORT_NAME
        print('Found Phase 1 outputs at:', RUN_ROOT)
    elif len(matches) > 1:
        print('Multiple possible Phase 1 runs found; set RUN_ROOT explicitly:')
        for path in matches:
            print(' -', path)
    else:
        print('Could not find the required two-seed Phase 1 folder automatically.')
        print('Expected each seed folder to contain best.pt and outputs/manifest.json.')
        print('Top-level Drive folders:', sorted(p.name for p in drive_root.iterdir()) if drive_root.exists() else 'Drive not mounted')
        legacy = drive_root/'SDM_Capstone'
        if legacy.exists():
            print('Found Ethan legacy project at:', legacy)
            print('Its checkpoint/features use a different format; this evaluator will not silently treat them as your two-seed run.')
print('Phase 1 inputs:', RUN_ROOT)
REPORT_ROOT.mkdir(parents=True,exist_ok=True)
print('Phase 2 outputs:', REPORT_ROOT)''')
md('## Source')
modules={name:(ROOT/'src'/name).read_text() for name in ['data.py','model.py','prepare_data.py','baselines.py','temperature_scaling.py','reliability.py','shift_data.py','prepare_shift_data.py','shift_evaluation.py']}
code('MODULES = '+repr(modules)+'''\nsource_hash = hashlib.sha256(json.dumps(MODULES,sort_keys=True).encode()).hexdigest()
source_record = REPORT_ROOT / 'notebook_source_sha256.txt'
if source_record.exists() and source_record.read_text() != source_hash:
    raise RuntimeError('Code changed: choose a new REPORT_NAME before continuing.')
source_record.write_text(source_hash)
archive = REPORT_ROOT / 'source'
archive.mkdir(exist_ok=True)
for name, text in MODULES.items():
    (SOURCE/name).write_text(text)
    (archive/name).write_text(text)
(REPORT_ROOT/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
print('Source ready.')''')
md('## Saved features')
code('''for seed in SEEDS:
    folder = RUN_ROOT/f'seed{seed}'
    needed = [folder/'best.pt',folder/'split_indices.npz',folder/'outputs'/'manifest.json']
    needed += [folder/'outputs'/f'{split}_{key}.npy' for split in ['train','cal','test_clean','test_svhn'] for key in ['features','logits','labels','ids']]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        print(f'Seed {seed} is missing {len(missing)} required files. First missing paths:')
        for path in missing[:8]:
            print(' -', path)
        raise FileNotFoundError(
            'Phase 1 artifacts are not available at RUN_ROOT. Check that Colab mounted the same Google account used for Phase 1, then set RUN_ROOT to the folder containing seed0/ and seed1/. This check does not start training.'
        )
    manifest = json.loads((folder/'outputs'/'manifest.json').read_text())
    print(f"Seed {seed}: best checkpoint epoch {manifest['checkpoint_epoch']}; {len(manifest['splits'])} recorded splits")
print('Required Phase 1 files found. The evaluator also checks hashes, shapes, and IDs.')''')
md('## Datasets')
code('''from shift_data import STANDARD_CORRUPTIONS, EXTRA_CORRUPTIONS, ALL_CORRUPTIONS
CORRUPTIONS = ['gaussian_noise','motion_blur','jpeg_compression'] if MODE == 'existing' else list(ALL_CORRUPTIONS)
INCLUDE_FASHION = MODE == 'expanded'
if MODE == 'expanded':
    assert torch.cuda.is_available(), 'Choose a GPU runtime for expanded inference.'
    from prepare_shift_data import prepare
    prepare(DATA_ROOT,CORRUPTIONS)
else:
    for seed in SEEDS:
        m = json.loads((RUN_ROOT/f'seed{seed}'/'outputs'/'manifest.json').read_text())
        expected = [f'test_c_{c}_sev{s}' for c in CORRUPTIONS for s in range(1,6)]
        assert all(s in m['splits'] for s in expected), 'Existing mode needs the original three corruption outputs.'
display(pd.DataFrame([{'corruption':c,'group':'standard' if c in STANDARD_CORRUPTIONS else 'extra'} for c in CORRUPTIONS]))''')
md('## Calibration and evaluation')
code('''command = [sys.executable,'-u',str(SOURCE/'shift_evaluation.py'),
           '--run_root',str(RUN_ROOT),'--report_root',str(REPORT_ROOT),
           '--data_root',str(DATA_ROOT),'--seeds',*[str(s) for s in SEEDS],
           '--corruptions',*CORRUPTIONS,'--targets',*[str(t) for t in TARGETS],
           '--min_accepted',str(MIN_CALIBRATION_ACCEPTED),
           '--workers',str(WORKERS),'--batch_size',str(BATCH_SIZE)]
if INCLUDE_FASHION:
    command.append('--include_fashion')
subprocess.run(command,check=True)
print('Finished. Proceed to reporting cells.')''')
md('## Results')
code('''completion = json.loads((REPORT_ROOT/'complete.json').read_text())
assert completion['seeds'] == SEEDS and completion['corruptions'] == CORRUPTIONS
selection = pd.read_csv(REPORT_ROOT/'selection.csv')
classes = pd.read_csv(REPORT_ROOT/'per_class.csv')
curves = pd.read_csv(REPORT_ROOT/'curves.csv')
ranked = pd.read_csv(REPORT_ROOT/'ranked.csv')
ood = pd.read_csv(REPORT_ROOT/'ood.csv')
figures = REPORT_ROOT/'figures';figures.mkdir(exist_ok=True)
policies = []
for seed in SEEDS:
    fitted = json.loads((REPORT_ROOT/f'seed{seed}'/'policies.json').read_text())
    print('Seed',seed,'temperature:',fitted['temperature'])
    for method, values in fitted['policies'].items():
        policies.extend(dict(seed=seed,method=method,**p) for p in values)
display(pd.DataFrame(policies))''')
md('## Accepted accuracy and coverage')
code('''clean = selection[(selection.split=='test_clean') & (selection.method!='all_predictions')]
display(clean[['seed','method','target','calibration_status','accepted','accepted_errors','accepted_accuracy','accuracy_ci_low','accuracy_ci_high','coverage','micro_recall','macro_recall','target_met']].round(4))
summary = pd.read_csv(REPORT_ROOT/'summary_by_seed.csv')
display(summary[summary.split=='test_clean'].round(4))
# Accuracy / coverage scatter: thresholds were chosen on calibration, not on this plot.
fig,ax=plt.subplots(figsize=(8,5))
for (method,target),group in clean.groupby(['method','target']):
    ax.scatter(group.coverage,group.accepted_accuracy,label=f'{method}, target {target:.0%}')
ax.axhline(.95,color='black',linestyle='--',label='95% test accuracy reference')
ax.set(xlabel='Coverage',ylabel='Accepted accuracy',title='Clean test: fixed calibration policies',xlim=(0,1),ylim=(0,1))
ax.legend(fontsize=8,bbox_to_anchor=(1.02,1));fig.tight_layout()
fig.savefig(figures/'clean_accuracy_coverage.png',dpi=160);plt.show()''')
md('## Confidence calibration')

code('''from reliability import calibration_bins, expected_calibration_error
from shift_evaluation import METHODS

method_index = {name:i for i,name in enumerate(METHODS)}

calibration_rows = []
bin_rows = []

for seed in SEEDS:
    cache = np.load(
        REPORT_ROOT/f'seed{seed}'/'score_cache'/'test_clean.npz'
    )

    correct = cache['predictions'] == cache['labels']

    for method in ['msp', 'temperature']:
        confidence = cache['scores'][:, method_index[method]]

        ece = expected_calibration_error(
            confidence,
            correct,
            n_bins=15
        )

        calibration_rows.append({
            'seed': seed,
            'method': method,
            'ece': ece,
        })

        for row in calibration_bins(
            confidence,
            correct,
            n_bins=15
        ):
            bin_rows.append({
                'seed': seed,
                'method': method,
                **row,
            })

calibration_results = pd.DataFrame(calibration_rows)
calibration_bins_df = pd.DataFrame(bin_rows)

display(calibration_results.round(4))

calibration_summary = (
    calibration_results
    .groupby('method')['ece']
    .agg(['mean', 'std'])
)

display(calibration_summary.round(4))

calibration_results.to_csv(
    REPORT_ROOT/'clean_calibration_ece.csv',
    index=False
)

calibration_bins_df.to_csv(
    REPORT_ROOT/'clean_calibration_bins.csv',
    index=False
)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, method in zip(axes, ['msp', 'temperature']):
    subset = calibration_bins_df[
        calibration_bins_df.method == method
    ]

    for seed, group in subset.groupby('seed'):
        group = group[group['count'] > 0]

        ax.plot(
            group.mean_confidence,
            group.accuracy,
            marker='o',
            label=f'seed {seed}'
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle='--',
        label='perfect calibration'
    )

    ax.set(
        xlabel='Mean confidence',
        ylabel='Observed accuracy',
        title=method,
        xlim=(0, 1),
        ylim=(0, 1)
    )

    ax.legend()

fig.suptitle('Clean CIFAR-100 reliability diagrams')
fig.tight_layout()

fig.savefig(
    figures/'clean_reliability_diagrams.png',
    dpi=160
)

plt.show()
''')
md('## Risk-coverage comparison')
code('''fig,ax=plt.subplots(figsize=(8,5))
for (seed,method),group in curves[curves.split=='test_clean'].groupby(['seed','method']):
    ax.plot(group.coverage,group.risk,label=f'{method}, seed {seed}',alpha=.8)
ax.axhline(.05,color='black',linestyle='--',label='5% error')
ax.set(xlabel='Coverage',ylabel='Risk (error rate)',title='Clean test risk–coverage');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(figures/'risk_coverage_clean.png',dpi=160);plt.show()
rank_summary = ranked[ranked.split=='test_clean'].groupby(['method','requested_coverage'])[['accepted_accuracy','aurc_discrete']].agg(['mean','std'])
display(rank_summary.round(4))
rank_summary.to_csv(REPORT_ROOT/'matched_coverage_clean_summary.csv')''')
md('## Corruption results')
code('''METHOD = 'msp'
TARGET = .95
corrupted = selection[selection.split.str.startswith('test_c_')].copy()
corrupted['corruption'] = corrupted.split.str.extract(r'^test_c_(.*)_sev[1-5]$')[0]
corrupted['severity'] = corrupted.split.str.extract(r'_sev([1-5])$')[0].astype(int)
corrupted['group'] = np.where(corrupted.corruption.isin(STANDARD_CORRUPTIONS),'standard','extra')
corrupted.to_csv(REPORT_ROOT/'corruption_diagnostics.csv',index=False)
chosen = corrupted[(corrupted.method==METHOD)&np.isclose(corrupted.target,TARGET)]
fig,axes=plt.subplots(1,3,figsize=(17,max(4,len(CORRUPTIONS)*.32)))
order=[c for c in ALL_CORRUPTIONS if c in CORRUPTIONS]
for ax,metric in zip(axes,['accepted_accuracy','coverage','macro_recall']):
    pivot=chosen.pivot_table(index='corruption',columns='severity',values=metric,aggfunc='mean',dropna=False).reindex(order)
    im=ax.imshow(np.ma.masked_invalid(pivot.to_numpy()),vmin=0,vmax=1,aspect='auto',cmap='viridis')
    ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(len(order)),[c+(' [extra]' if c in EXTRA_CORRUPTIONS else '') for c in order])
    ax.set(title=metric,xlabel='Severity');fig.colorbar(im,ax=ax)
fig.suptitle(f'{METHOD}: target {TARGET:.0%}; mean across seeds (blank = undefined)')
fig.tight_layout();fig.savefig(figures/'corruption_policy_heatmaps.png',dpi=160);plt.show()
# Keep zero-admission counts visible beside means.
corruption_summary=chosen.groupby(['group','corruption','severity']).agg(accepted_accuracy=('accepted_accuracy','mean'),coverage=('coverage','mean'),macro_recall=('macro_recall','mean'),zero_coverage_seeds=('accepted',lambda x:int((x==0).sum())))
display(corruption_summary.round(4))
corruption_summary.to_csv(REPORT_ROOT/f'corruption_{METHOD}_target95_summary.csv')''')
md('## Per-class errors and recall')
code('''SPLIT = 'test_clean'  # e.g. 'test_c_gaussian_noise_sev5'
SEED = SEEDS[0]
key=f'{METHOD}_{TARGET:.2f}'
matrices=np.load(REPORT_ROOT/f'seed{SEED}'/'confusion'/f'{SPLIT}.npz')
fig,axes=plt.subplots(1,2,figsize=(15,6))
for ax,name,title in zip(axes,['all_predictions',key],['Before abstention','After abstention (last column = rejected)']):
    matrix=matrices[name]
    normalized=matrix/np.maximum(matrix.sum(1,keepdims=True),1)
    im=ax.imshow(normalized,vmin=0,vmax=1,aspect='auto',cmap='magma')
    ax.set(title=title,xlabel='Predicted class ID / reject',ylabel='True class ID')
    fig.colorbar(im,ax=ax)
fig.suptitle(f'{SPLIT}, seed {SEED}');fig.tight_layout()
fig.savefig(figures/f'confusion_{SPLIT}_seed{SEED}.png',dpi=180);plt.show()
subset=classes[(classes.split==SPLIT)&(classes.seed==SEED)&(classes.method==METHOD)&np.isclose(classes.target,TARGET)]
display(subset.sort_values('recall')[['class_id','support','precision','recall','class_coverage','false_positive','false_negative','rejected']].head(20).round(4))
# Most common classification confusions before rejection.
wrong=matrices['all_predictions'][:,:100].copy();np.fill_diagonal(wrong,0)
flat=np.argsort(wrong.ravel())[::-1][:20]
display(pd.DataFrame([dict(true_class=int(i//100),predicted_class=int(i%100),errors=int(wrong.ravel()[i])) for i in flat if wrong.ravel()[i]>0]))''')
md('## OOD detection')
code('''display(ood.groupby(['split','method'])[['auroc_id_positive','fpr95_ood_acceptance','achieved_id_tpr']].agg(['mean','std']).round(4))
ood_policy=selection[selection.ood_rejection.notna()].copy()
id_policy=selection[(selection.split=='test_clean')&(selection.method!='all_predictions')][['seed','method','target','coverage','accepted_accuracy']]
joined=ood_policy.merge(id_policy,on=['seed','method','target'],suffixes=('','_clean'))
display(joined[['seed','split','method','target','ood_acceptance','ood_rejection','coverage_clean','accepted_accuracy_clean']].round(4))
joined.to_csv(REPORT_ROOT/'ood_vs_clean_policy.csv',index=False)
fig,ax=plt.subplots(figsize=(8,5))
for split in ['test_clean','test_svhn']+(['test_fashion_mnist'] if INCLUDE_FASHION else []):
    cache=np.load(REPORT_ROOT/f'seed{SEEDS[0]}'/'score_cache'/f'{split}.npz')
    ax.hist(cache['scores'][:,0],bins=np.linspace(0,1,41),density=True,histtype='step',label=split)
ax.set(xlabel='MSP',ylabel='Density',title=f'ID/OOD score distributions, seed {SEEDS[0]}');ax.legend()
fig.tight_layout();fig.savefig(figures/'ood_msp_distributions.png',dpi=160);plt.show()''')
md('## Summary')
code('''clean95=clean[np.isclose(clean.target,.95)]
text=[f'# Phase 2 baseline run ({MODE})', '',f'Seeds: {SEEDS}; corruptions: {len(CORRUPTIONS)} × five severities.',
      'Thresholds fit on a separate calibration subset and frozen for evaluation.', '',
      '## Clean test results at the 95% calibration target']
for method,group in clean95.groupby('method'):
    accepted_mean = group.accepted_accuracy.mean()
    accepted_text = f'{accepted_mean:.2%}' if np.isfinite(accepted_mean) else 'undefined (no accepted predictions)'
    text.append(f"- {method}: mean accepted accuracy {accepted_text}, mean coverage {group.coverage.mean():.2%}, mean macro recall {group.macro_recall.mean():.2%}; zero-coverage seeds {int((group.accepted==0).sum())}/{len(group)}.")
text += ['', '## Interpretation',
         '- The empirical 95% target is not a guarantee; consult per-seed counts and intervals.',
         '- OOD labels are never evaluated as CIFAR classification labels.',
         '- Corrupted test images are paired with clean images; conditions are not independent samples.',
         '- Two backbone seeds provide only a preliminary variability estimate.',
         '- Test diagnostics are exploratory if they guide subsequent development.',
         '- This benchmark does not establish demographic fairness or real-world deployment safety.',
         '', 'Tables: selection.csv, per_class.csv, ranked.csv, ood.csv, summary_by_seed.csv.',
         'Figures: figures/. Score caches and frozen policies: seedN/.']
(REPORT_ROOT/'TEAM_SUMMARY.md').write_text('\\n'.join(text)+'\\n')
print('\\n'.join(text))
print('Reports saved to:',REPORT_ROOT)''')
for i,c in enumerate(cells):c['id']=f'shift-{i:03d}'
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(colab=dict(name='phase2_shift_colab.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),accelerator='GPU'),cells=cells)
(ROOT / 'notebooks' / 'phase2_shift_colab.ipynb').write_text(json.dumps(nb,indent=1)+'\n')
print('Wrote',len(cells),'cells')
