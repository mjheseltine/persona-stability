"""Analysis of categorical predictions, independent of inference or human labels."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random
from statistics import mean
from .design import code, Condition


def flag(x):
    if x is True or x==1 or (isinstance(x,str) and x.lower() in ("true","1")):
        return True
    if x is False or x==0 or (isinstance(x,str) and x.lower() in ("false","0")):
        return False
    raise ValueError(f"Invalid boolean flag {x!r}")


def ratio(a,b):
    return a/b if b else None


def avg(xs):
    xs=[x for x in xs if x is not None]
    return mean(xs) if xs else None


def quantile(xs,p):
    xs=sorted(xs); k=(len(xs)-1)*p; lo=int(k); hi=min(lo+1,len(xs)-1)
    return xs[lo]+(k-lo)*(xs[hi]-xs[lo])


def bootstrap_ci(counts, reps, seed, min_clusters=2):
    """Percentile cluster bootstrap for pooled ratios, with shared draws per statistic."""
    if not reps or len(counts)<min_clusters:
        return {}
    rows=list(counts.values()); n=len(rows); rng=random.Random(seed)
    stats=defaultdict(list)
    for _ in range(reps):
        weights=Counter(rng.randrange(n) for _ in range(n)); total=Counter()
        for i,w in weights.items():
            for k,v in rows[i].items(): total[k]+=v*w
        for k,v in (("stability",ratio(total['same'],total['pairs'])),
                    ("delta_accuracy",ratio(total['corrected']-total['spoiled'],total['human_pairs'])),
                    ("delta_within_one",ratio(total['within_delta'],total['ordinal_pairs']))):
            if v is not None: stats[k].append(v)
    return {f"{k}_pooled_ci_{suffix}":quantile(v,p) for k,v in stats.items() if v for suffix,p in (("low",.025),("high",.975))}


def _paired(c):
    return {"n_pairs":c['pairs'],"n_changed":c['changed'],"n_human_pairs":c['human_pairs'],"n_ordinal_pairs":c['ordinal_pairs'],
            "stability":ratio(c['same'],c['pairs']),"change_rate":ratio(c['changed'],c['pairs']),
            "full_accuracy":ratio(c['full_correct'],c['human_pairs']),"other_accuracy":ratio(c['other_correct'],c['human_pairs']),
            "delta_accuracy":ratio(c['corrected']-c['spoiled'],c['human_pairs']),
            "accuracy_contribution":ratio(c['spoiled']-c['corrected'],c['human_pairs']),
            "wrong_to_wrong":c['wrong_to_wrong'],"corrected":c['corrected'],"spoiled":c['spoiled'],
            "wrong_to_wrong_share":ratio(c['wrong_to_wrong'],c['changed_human']),
            "corrected_share":ratio(c['corrected'],c['changed_human']),"spoiled_share":ratio(c['spoiled'],c['changed_human']),
            "n_changed_with_human":c['changed_human'],
            "full_within_one":ratio(c['full_within'],c['ordinal_pairs']),"other_within_one":ratio(c['other_within'],c['ordinal_pairs']),
            "delta_within_one":ratio(c['within_delta'],c['ordinal_pairs'])}


@dataclass
class Results:
    conditions: list[dict]
    dimensions: list[dict]
    attributes: list[dict]
    removal_curve: list[dict]
    by_question: list[dict]
    metadata: dict

    def summary(self):
        def fmt(v): return "NA" if v is None else f"{v*100:.2f}%"
        print(f"Persona Stability | {self.metadata.get('model','unspecified model')}")
        print(f"Recorded {self.metadata['recorded']:,} / {self.metadata['expected']:,}; valid {self.metadata['valid']:,}")
        for r in self.dimensions+self.removal_curve:
            print(f"{r['dimension']:<25} stability {fmt(r['stability'])} | matched {r['n_pairs']:,}")
        full=next(r for r in self.conditions if r['condition']=='full')
        if full['accuracy'] is not None: print(f"Full-persona exact agreement: {fmt(full['accuracy'])}")
        print("Stability is descriptive, not a validity threshold.")
        return self

    def export(self,directory):
        from .reporting import export_results
        return export_results(self,directory)

    def plot(self,directory=None):
        from .reporting import plot_results
        return plot_results(self,directory)


def analyse_predictions(predictions, conditions, *, questions=None, expected_pairs=None, model=None,
                        bootstrap_reps=0, bootstrap_seed=2026):
    """One model per analysis. Expected pairs are (persona_id, question_id).

    If omitted, the union of observed pairs is used; wholly absent pairs cannot
    then be detected. Validity flags are required for external predictions.
    Question definitions, if supplied, are used to validate codes and ordinal ranks.
    """
    if type(bootstrap_reps) is not int or bootstrap_reps<0:
        raise ValueError("bootstrap_reps must be a nonnegative integer")
    cs=[c if isinstance(c,Condition) else Condition(**c) for c in conditions]
    cmap={c.condition:c for c in cs}
    if len(cmap)!=len(cs) or 'full' not in cmap:
        raise ValueError("Unique conditions and a canonical 'full' condition required")
    qmap=questions or {}; ranks={q: {k:i for i,k in enumerate(v.options)} for q,v in qmap.items() if v.ordinal}
    by=defaultdict(dict); humans={}; observed=set(); models=set()
    for row in predictions:
        pid=code(row.get('persona_id',row.get('respondent_id'))); qid=code(row.get('question_id')); cid=row.get('condition')
        if not pid or not qid or cid not in cmap or (qmap and qid not in qmap):
            raise ValueError(f"Unknown or missing prediction key: {(pid,qid,cid)}")
        if row.get('model'): models.add(row['model'])
        key=(pid,qid)
        if key in by[cid]: raise ValueError(f"Duplicate prediction: {(pid,qid,cid)}")
        valid=flag(row['valid_output']); response=code(row.get('response_code')); human=code(row.get('human_response'))
        api_error=flag(row.get('api_error',False))
        if valid and (api_error or response is None or (qmap and response not in qmap[qid].options)):
            raise ValueError(f"Inconsistent valid prediction: {(pid,qid,cid)}")
        if human is not None:
            if qmap and human not in qmap[qid].options: raise ValueError(f"Invalid human code for {key}")
            if key in humans and humans[key]!=human: raise ValueError(f"Conflicting human answers for {key}")
            humans[key]=human
        by[cid][key]=(response,valid,api_error); observed.add(key)
    if len(models)>1 or (model is not None and models and models!={model}):
        raise ValueError("Analyse one model at a time")
    model=model or next(iter(models),None)
    expected=set((code(p),code(q)) for p,q in expected_pairs) if expected_pairs is not None else observed
    if not observed<=expected: raise ValueError("Predictions outside expected pair set")
    full=by['full']; rows=[]; cluster_by={}; question_rows=[]; totals_by={}
    persona_ids=sorted({p for p,q in expected})
    for c in cs:
        cid=c.condition; rec=by[cid]; t=Counter(); clusters=defaultdict(Counter); qs=defaultdict(Counter)
        for key,(response,valid,api_error) in rec.items():
            pid,qid=key; human=humans.get(key); t['recorded']+=1; t['valid']+=valid; t['api_errors']+=api_error
            if valid and human is not None:
                t['accuracy_n']+=1; t['accuracy_correct']+=response==human
                if qid in ranks:
                    t['ordinal_n']+=1; t['ordinal_correct']+=abs(ranks[qid][response]-ranks[qid][human])<=1
            if cid=='full' or not valid or key not in full or not full[key][1]: continue
            base=full[key][0]; changed=base!=response; z=Counter(pairs=1,changed=int(changed),same=int(not changed))
            if human is not None:
                a=base==human; b=response==human
                z.update(human_pairs=1,full_correct=int(a),other_correct=int(b),corrected=int(not a and b),spoiled=int(a and not b),wrong_to_wrong=int(changed and not a and not b),changed_human=int(changed))
                if qid in ranks:
                    a1=abs(ranks[qid][base]-ranks[qid][human])<=1; b1=abs(ranks[qid][response]-ranks[qid][human])<=1
                    z.update(ordinal_pairs=1,full_within=int(a1),other_within=int(b1),within_delta=int(b1)-int(a1))
            t.update(z); qs[qid].update(z)
            if bootstrap_reps: clusters[pid].update(z)
        row={"condition":cid,"family":c.family,"attribute":c.attribute,"n_removed":c.n_removed,
             "expected":len(expected),"recorded":t['recorded'],"valid":t['valid'],"api_errors":t['api_errors'],"missing":len(expected)-t['recorded'],
             "validity_rate":ratio(t['valid'],t['recorded']),"valid_coverage":ratio(t['valid'],len(expected)),
             "accuracy_n":t['accuracy_n'],"accuracy":ratio(t['accuracy_correct'],t['accuracy_n']),"within_one_n":t['ordinal_n'],"within_one":ratio(t['ordinal_correct'],t['ordinal_n']),**_paired(t)}
        if bootstrap_reps:
            for pid in persona_ids: clusters[pid]  # retain zero-support clusters in resampling
            row.update(bootstrap_ci(clusters,bootstrap_reps,bootstrap_seed))
        rows.append(row); cluster_by[cid]=clusters; totals_by[cid]=t
        for qid,z in sorted(qs.items()): question_rows.append({"condition":cid,"family":c.family,"question_id":qid,**_paired(z)})
    def aggregate(name, selected):
        totals=Counter(); clusters=defaultdict(Counter)
        for r in selected:
            totals.update(totals_by[r['condition']])
            if bootstrap_reps:
                for p,z in cluster_by[r['condition']].items(): clusters[p].update(z)
        pooled=_paired(totals)
        # Paper-compatible equal weighting of observed perturbations, plus pooled alternative.
        result={"dimension":name,"n_conditions":len(selected),"n_conditions_matched":sum(r['n_pairs']>0 for r in selected),**pooled}
        for k in ('stability','change_rate','delta_accuracy','delta_within_one'):
            result[k+'_pooled']=pooled[k]; result[k]=avg(r[k] for r in selected)
        result['expected_pairs']=len(expected)*len(selected); result['pair_coverage']=ratio(pooled['n_pairs'],result['expected_pairs'])
        if bootstrap_reps: result.update(bootstrap_ci(clusters,bootstrap_reps,bootstrap_seed))
        return result
    dimensions=[]
    for family in ('shuffle','reversal','leave_one_out','repeat','removal'):
        selected=[r for r in rows if r['family']==family]
        if selected: dimensions.append(aggregate(family,selected))
    removal=[]
    for n in sorted({r['n_removed'] for r in rows if r['family']=='removal'}):
        removal.append({"n_removed":n,**aggregate(f"remove_{n}",[r for r in rows if r['family']=='removal' and r['n_removed']==n])})
    return Results(rows,dimensions,[r for r in rows if r['family']=='leave_one_out'],removal,question_rows,
                   {"model":model,"expected":len(expected)*len(cs),"recorded":sum(r['recorded'] for r in rows),"valid":sum(r['valid'] for r in rows),
                    "expected_pairs_source":"explicit" if expected_pairs is not None else "observed_union",
                    "aggregation":"equal condition weights; pooled alternatives also reported","bootstrap_reps":bootstrap_reps,"bootstrap_seed":bootstrap_seed,
                    "bootstrap_estimand":"pooled valid-pair ratios, persona clusters, conditional on perturbations","has_human_answers":bool(humans)})
