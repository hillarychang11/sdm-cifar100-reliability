"""Plot per-class acceptance and calibration evidence directly from the ZIP.

No inference or training. Requires matplotlib. Example:
python scripts/plot_per_class_calibration.py --archive artifacts/calibration_pair.zip --out results/per_class_review
"""
import argparse
import json
import math
from pathlib import Path
import zipfile


CLASS_NAMES={10:'Bowl',12:'Bridge',16:'Can',17:'Castle',31:'Elephant',55:'Otter'}
CONFIGS=[('failed_A_with10','Configuration A: includes bowl'),
         ('successful_B_without10','Configuration B: replaces bowl with otter')]


def analyze(archive):
    records=[]
    with zipfile.ZipFile(archive) as z:
        for folder,label in CONFIGS:
            mapping=json.loads(z.read(f'{folder}/class_mapping.json'))['original_classes']
            report=json.loads(z.read(f'{folder}/test_report.json'))['evaluation']
            manifest=json.loads(z.read(f'{folder}/model_artifact/manifest.json'))
            calibration=[json.loads(line) for line in z.read(f'{folder}/calibration_rows.jsonl').decode().splitlines() if line.strip()]
            support={r['class']:r['count'] for r in report['overall']['byTrueClass']}
            assert sum(support.values())==report['overall']['marginal']['count']
            levels=report['centroid']['perAlphaCumulative']
            # Union of the successful control's available rungs; alpha=.95
            # remains explicit even if no qualifying region exists.
            alphas=[.65,.75,.85,.95]
            policies=[]
            for alpha in alphas:
                qualifying=[r for r in levels if float(r['alpha'])>=alpha-1e-9]
                level=min(qualifying,key=lambda r:float(r['alpha'])) if qualifying else None
                accepted={r['class']:r['count'] for r in level['byTrueClass']} if level else {}
                if level:assert sum(accepted.values())==level['admissionCount']
                policies.append(dict(alpha=alpha,fitted_region_exists=any(float(r['alpha'])>=alpha-1e-9 for r in manifest['regions']),
                    per_class=[dict(original_class=c,test_n=support[i],accepted=accepted.get(i,0),
                                    coverage=accepted.get(i,0)/support[i]) for i,c in enumerate(mapping)]))
            class_stats=[]
            for i,c in enumerate(mapping):
                rows=[r for r in calibration if r['label']==i]
                eligible=[r for r in rows if math.floor(float(r['qPrime']))>manifest['configuration']['oodLimit']]
                assert rows
                class_stats.append(dict(original_class=c,n=len(rows),eligible_n=len(eligible),
                    accuracy=sum(r['label']==r['prediction'] for r in rows)/len(rows),
                    max_eligible_true_probability=max((r['sdm'][i] for r in eligible),default=None),
                    eligible_true_probabilities=[r['sdm'][i] for r in eligible]))
            records.append(dict(configuration=folder,label=label,classes=mapping,policies=policies,
                                test_accuracy=report['overall']['marginal']['accuracy'],
                                region_alphas=[r['alpha'] for r in manifest['regions']],
                                calibration_class_stats=class_stats))
    return records


def plot(records,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors=['#4c78a8','#59a14f','#f28e2b','#b07aa1']
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.4),sharey=True)
    for ax,record in zip(axes,records):
        for j,policy in enumerate(record['policies']):
            positions=[i+(j-1.5)*.19 for i in range(5)]
            values=[r['coverage'] for r in policy['per_class']]
            ax.bar(positions,values,width=.18,color=colors[j],label=f"alpha >= {policy['alpha']:.2f}")
        ax.set_xticks(range(5),[f'{CLASS_NAMES[c]}\n(class {c})' for c in record['classes']])
        ax.set_ylim(0,1)
        ax.set_title(record['label'],fontsize=12)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if not record['region_alphas']:
            ax.text(2,.45,'No fitted positive-alpha regions\n0% acceptance for every class',ha='center',fontsize=12)
        ax.text(.5,-.23,f"Overall test accuracy: {100*record['test_accuracy']:.1f}%",transform=ax.transAxes,ha='center')
    axes[0].set_ylabel('Accepted test images / all test images in each true class')
    handles,legend_labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=4,frameon=False)
    fig.suptitle('Per-class SDM acceptance at fixed alpha requirements',fontsize=16,y=.99)
    fig.text(.5,.015,'One exported model per configuration; 100 test images per class. Class replacement changes the task. No new fitting or inference.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.80,bottom=.27,left=.08,right=.98,wspace=.10)
    fig.savefig(out/'per_class_acceptance.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(13.5,5.5),sharey=True)
    for ax,record in zip(axes,records):
        for i,r in enumerate(record['calibration_class_stats']):
            values=r['eligible_true_probabilities'];n=len(values)
            # Deterministic horizontal spread; no resampling or fitted curve.
            xs=[i+((j%9)-4)*.025 for j in range(n)]
            ax.scatter(xs,values,s=15,alpha=.50,color='#4c78a8')
            ax.text(i,1.025,f"{100*r['accuracy']:.0f}%",ha='center',fontsize=10)
        ax.axhline(.55,color='#c44e52',linestyle='--',linewidth=1.3)
        ax.set_xticks(range(5),[f'{CLASS_NAMES[c]}\n(class {c})' for c in record['classes']])
        ax.set_ylim(-.035,1.12);ax.set_title(record['label'],fontsize=12)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('True-class SDM probability in eligible calibration rows')
    axes[1].text(4.4,.56,'alpha = 0.55',ha='right',color='#c44e52',fontsize=10)
    fig.suptitle('High class accuracy can coexist with weak calibration probabilities',fontsize=16)
    fig.text(.5,.91,'Percentages above each class show point-prediction accuracy on all 50 calibration images.',ha='center',fontsize=10)
    fig.text(.5,.025,'Dots show eligible calibration rows; dashed line is the lowest rung in the 0.05 alpha grid. These are not test acceptance rates.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.82,bottom=.19,left=.075,right=.98,wspace=.10)
    fig.savefig(out/'per_class_calibration_evidence.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=Path(__file__).resolve().parents[1] / 'artifacts' / 'calibration_pair.zip')
    parser.add_argument('--out',type=Path,default=Path('results/per_class_review'))
    args=parser.parse_args()
    records=analyze(args.archive)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'per_class_summary.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    plot(records,args.out)
    print(f'Wrote two figures and per_class_summary.json to {args.out.resolve()}')
    for record in records:
        print(record['label'])
        policy=next(p for p in record['policies'] if p['alpha']==.95)
        print('alpha >= .95 acceptance:',[(CLASS_NAMES[r['original_class']],r['accepted'],r['test_n']) for r in policy['per_class']])


if __name__=='__main__':
    main()
