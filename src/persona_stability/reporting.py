"""CSV/JSON/Markdown reports and optional matplotlib figures."""
import csv
import json
from pathlib import Path


def export_results(results,directory):
    p=Path(directory); p.mkdir(parents=True,exist_ok=True)
    for name in ('conditions','dimensions','attributes','removal_curve','by_question'):
        rows=getattr(results,name); fields=list(dict.fromkeys(k for r in rows for k in r))
        with (p/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            if fields:
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    (p/'summary.json').write_text(json.dumps({'metadata':results.metadata,'dimensions':results.dimensions,'removal_curve':results.removal_curve},indent=2,allow_nan=False),encoding='utf-8')
    def fmt(x): return 'NA' if x is None else f'{x*100:.2f}'
    lines=['# Persona Stability report','',f"Model: {results.metadata.get('model') or 'not specified'}",'',f"Recorded {results.metadata['recorded']:,} / {results.metadata['expected']:,}; valid {results.metadata['valid']:,}.",'', '| Diagnostic | Stability (%) | Changed (%) | Matched pairs | Accuracy change (pp) |','|---|---:|---:|---:|---:|']
    for r in results.dimensions+results.removal_curve:
        lines.append(f"| {r['dimension']} | {fmt(r['stability'])} | {fmt(r['change_rate'])} | {r['n_pairs']} | {fmt(r['delta_accuracy'])} |")
    lines+=['','Rates use matched valid predictions. Dimension estimates equally weight perturbations with valid pairs; pooled estimates and coverage are in CSV files. Accuracy change is alternative minus full. NA means unavailable. No universal stability threshold is implied.']
    (p/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return p


def plot_results(results,directory=None):
    try: import matplotlib.pyplot as plt
    except ImportError as e: raise ImportError("Install the optional plotting extra: pip install 'persona-stability[plots]'") from e
    p=Path(directory) if directory else None
    if p: p.mkdir(parents=True,exist_ok=True)
    figs={}
    def finish(name,fig):
        fig.tight_layout(); figs[name]=fig
        if p:
            for ext in ('pdf','png'): fig.savefig(p/f'{name}.{ext}',dpi=200,bbox_inches='tight')
    rows=[r for r in results.dimensions if r['stability'] is not None and r['dimension'] in ('shuffle','reversal','repeat')]
    if rows:
        fig,ax=plt.subplots(figsize=(6,3.5)); ax.barh([r['dimension'] for r in rows],[100*r['stability'] for r in rows]); ax.set_xlim(0,100); ax.set_xlabel('Responses retained (%)'); ax.set_title('Order and repeat stability'); ax.invert_yaxis(); finish('ordering_stability',fig)
    rows=[r for r in results.attributes if r['change_rate'] is not None]
    if rows:
        rows=sorted(rows,key=lambda r:r['change_rate'],reverse=True)
        fig,ax=plt.subplots(figsize=(7,max(3,0.32*len(rows)+1.5))); ax.barh([r['attribute'] for r in rows],[100*r['change_rate'] for r in rows]); ax.set_xlim(0,100); ax.invert_yaxis(); ax.set_xlabel('Responses changed (%)'); ax.set_title('Conditional attribute sensitivity'); finish('attribute_sensitivity',fig)
    rows=[r for r in results.removal_curve if r['stability'] is not None]
    if rows:
        fig,ax=plt.subplots(figsize=(6,4)); ax.plot([0]+[r['n_removed'] for r in rows],[100]+[100*r['stability'] for r in rows],marker='o'); ax.set_ylim(0,105); ax.set_xlabel('Attributes removed'); ax.set_ylabel('Responses retained (%)'); ax.set_title('Information-removal stability'); finish('information_removal',fig)
    rows=[r for r in results.conditions if r['family'] in ('full','baseline') and r['accuracy'] is not None]
    if rows:
        fig,ax=plt.subplots(figsize=(7,3.8)); ax.barh([r['condition'] for r in rows],[100*r['accuracy'] for r in rows]); ax.set_xlim(0,100); ax.invert_yaxis(); ax.set_xlabel('Exact agreement (%)'); ax.set_title('Human-response agreement'); finish('baseline_accuracy',fig)
    rows=[r for r in results.attributes if r['accuracy_contribution'] is not None]
    if rows:
        fig,ax=plt.subplots(figsize=(7,max(3,0.32*len(rows)+1.5))); ax.barh([r['attribute'] for r in rows],[100*r['accuracy_contribution'] for r in rows]); ax.axvline(0,color='grey',linestyle='--'); ax.invert_yaxis(); ax.set_xlabel('Retaining attribute: accuracy contribution (pp)'); finish('attribute_fidelity',fig)
    return figs
