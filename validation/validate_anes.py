"""Optional regression test against the author's existing compact ANES exports.

Usage: python validation/validate_anes.py /path/to/analysis_eight_models_full.zip
No data are bundled. Condition families are recovered from names, not regenerated.
This tests the metric engine, not inference or the original sampling procedure.
"""
import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path
from persona_stability import Condition, analyse_predictions


def condition(name):
    if name=='full': return Condition(name,'full')
    if name=='reversed': return Condition(name,'reversal')
    if name.startswith('shuffle_'): return Condition(name,'shuffle')
    if name.startswith('remove_'): return Condition(name,'leave_one_out',n_removed=1,attribute=name[7:])
    m=re.match(r'random_remove_(\d+)_\d+$',name)
    if m: return Condition(name,'removal',n_removed=int(m[1]))
    if name in ('no_persona','demographics_only','politics_only'): return Condition(name,'baseline')
    raise ValueError(f'Unknown ANES condition {name}')


def run(archive,model_filter=None):
    checks=[]
    with zipfile.ZipFile(archive) as z:
        files=[n for n in z.namelist() if n.endswith('/compiled_compact.csv')]
        for n in files:
            model=n.split('/')[-2]
            if model_filter and model not in model_filter: continue
            base=n.rsplit('/',1)[0]+'/'
            def read(name):
                with z.open(name) as f: return list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')))
            expected=read(base+'paired_full_vs_conditions.csv'); accuracies=read(base+'accuracy_by_condition.csv')
            names=['full']+[r['condition'] for r in expected]; cs=[condition(c) for c in names]
            def rows():
                with z.open(n) as f:
                    for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                        # Original analysis requires both eligible human answers and valid model outputs.
                        r['valid_output']=r['is_valid_pair']; yield r
            results=analyse_predictions(rows(),cs,model=model)
            actual={r['condition']:r for r in results.conditions}; diffs=[]; n_checks=0
            def check(a,b):
                nonlocal n_checks
                diffs.append(abs(float(a)-float(b))); n_checks+=1
            for r in expected:
                a=actual[r['condition']]
                for new,old in [('n_pairs','n_pairs'),('change_rate','response_change_rate'),('full_accuracy','full_accuracy'),('other_accuracy','other_accuracy'),('delta_accuracy','delta_accuracy'),('corrected','corrected'),('spoiled','spoiled')]: check(a[new],r[old])
            for r in accuracies:
                check(actual[r['condition']]['accuracy'],r['accuracy']); check(actual[r['condition']]['accuracy_n'],r['n'])
            for r in read(base+'stability_by_number_removed.csv'):
                a=next(x for x in results.removal_curve if x['n_removed']==int(r['n_removed'])); check(a['change_rate'],r['change_rate']); check(a['delta_accuracy'],r['delta_accuracy'])
            err=max(diffs,default=0); record={'model':model,'recorded':results.metadata['recorded'],'checks':n_checks,'max_abs_difference':err,'passed':err<1e-10}
            checks.append(record); print(record,flush=True)
    if not checks or not all(x['passed'] for x in checks): raise AssertionError(checks)
    return checks

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('archive'); p.add_argument('--models',nargs='+'); p.add_argument('--output'); a=p.parse_args(); checks=run(a.archive,a.models)
    if a.output: Path(a.output).write_text(json.dumps(checks,indent=2),encoding='utf-8')
