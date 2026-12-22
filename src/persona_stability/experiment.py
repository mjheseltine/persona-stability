"""High-level interface: plan, checkpoint, run, exchange batches, analyse."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
from .design import load_personas,load_questions,read_records,code,generate_conditions
from .prompts import PromptTemplate,parse_response
from .providers import get_provider,Completion
from .storage import Storage,dumps
from .metrics import analyse_predictions

class StabilityExperiment:
    def __init__(self,personas,questions,provider,model=None,*,seed=42,output_dir='stability_run',
                 id_column='persona_id',attributes=None,human_responses=None,eligible_only=False,
                 prompt_template=None,provider_settings=None):
        self.personas,self.attributes=load_personas(personas,id_column,attributes)
        self.questions=load_questions(questions)
        self.provider=get_provider(provider,model,provider_settings or {})
        self.seed=seed; self.output_dir=Path(output_dir); self.template=prompt_template or PromptTemplate()
        self.humans={}
        if human_responses is not None:
            for r in read_records(human_responses):
                p=code(r.get('persona_id',r.get(id_column))); q=code(r.get('question_id')); h=code(r.get('human_response'))
                if p not in self.personas or q not in self.questions: raise ValueError(f'Unknown human-response key {(p,q)}')
                if (p,q) in self.humans: raise ValueError(f'Duplicate human-response key {(p,q)}')
                if h not in self.questions[q].options: raise ValueError(f'Invalid human response {(p,q,h)}; omit ineligible rows')
                self.humans[p,q]=h
        if eligible_only and human_responses is None: raise ValueError('eligible_only requires human responses')
        self.pairs=[(p,q) for p in self.personas for q in self.questions if not eligible_only or (p,q) in self.humans]
        if not self.pairs: raise ValueError('No eligible pairs')
        self.eligible_only=eligible_only; self.conditions=generate_conditions(self.attributes,seed=seed); self.storage=None
    def configure(self,**kwargs):
        if self.storage is not None: raise RuntimeError('Cannot change a prepared run; create a new experiment directory')
        self.conditions=generate_conditions(self.attributes,seed=self.seed,**kwargs)
        return self
    def plan(self):
        return {'personas':len(self.personas),'questions':len(self.questions),'eligible_pairs':len(self.pairs),
                'conditions':len(self.conditions),'requests':len(self.pairs)*len(self.conditions),'model':self.provider.model}
    def prepare(self):
        if self.storage is not None: return self
        manifest={'schema_version':1,'package_version':'0.1.0','seed':self.seed,'provider':self.provider.specification(),
                  'attributes':self.attributes,'personas':self.personas,'questions':[asdict(q) for q in self.questions.values()],
                  'conditions':[c.to_dict() for c in self.conditions],'prompt_template':asdict(self.template),
                  'eligible_only':self.eligible_only,'human_responses':[[p,q,h] for (p,q),h in sorted(self.humans.items())]}
        fingerprint=hashlib.sha256(dumps(manifest).encode()).hexdigest(); manifest['fingerprint']=fingerprint
        def requests():
            for p,q in self.pairs:
                for c in self.conditions:
                    rid='ps-'+hashlib.sha256(dumps([fingerprint,p,q,c.condition]).encode()).hexdigest()[:48]
                    system,user=self.template.render(self.personas[p],c,self.questions[q])
                    yield (rid,p,q,c.condition,system,user,self.humans.get((p,q)))
        storage=Storage(self.output_dir); storage.initialize(manifest,requests()); self.storage=storage
        return self
    def _record(self,r,completion=None,error=None):
        if error is None:
            if not isinstance(completion,Completion): raise TypeError('Provider must return Completion')
            raw=completion.text; c,err=parse_response(raw,self.questions[r['question_id']].options)
            result={'raw':raw,'response_code':c,'valid_output':err is None,'api_error':False,'error':err,'usage':completion.usage or {},'actual_model':completion.actual_model,'finish_reason':completion.finish_reason}
        else:
            result={'raw':None,'response_code':None,'valid_output':False,'api_error':True,'error':str(error),'usage':{},'actual_model':None,'finish_reason':None}
        return self.storage.record(r['id'],result)
    def status(self):
        self.prepare(); return self.storage.status()
    def run(self,*,confirm=False,max_requests=None,retry_errors=False,stop_on_error=True,progress_every=100):
        if confirm is not True: raise RuntimeError('Explicit confirm=True required before inference (may cost money).')
        if max_requests is not None and (type(max_requests) is not int or max_requests<0): raise ValueError('Invalid max_requests')
        self.prepare()
        # Materialize pending IDs to avoid holding a SQLite read lock during writes.
        pending=list(self.storage.pending(retry_errors,max_requests))
        for i,r in enumerate(pending,1):
            try: completion=self.provider.complete(r['system'],r['user'])
            except Exception as e:
                self._record(r,error=e)
                if stop_on_error: raise RuntimeError(f'Inference failed for {r["id"]}; checkpoint saved. Use retry_errors=True after fixing the issue.') from e
            else: self._record(r,completion)
            if progress_every and i%progress_every==0: print(f'Processed {i:,}/{len(pending):,} in this invocation')
        return self.status()
    def predictions(self):
        self.prepare(); return self.storage.predictions(self.provider.model)
    def export_predictions(self,path=None):
        p=Path(path or self.output_dir/'predictions.jsonl'); p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_suffix(p.suffix+'.tmp')
        with tmp.open('w',encoding='utf-8') as f:
            for r in self.predictions(): f.write(dumps(r)+'\n')
        tmp.replace(p); return p
    def analyse(self,*,bootstrap_reps=0,bootstrap_seed=2026):
        return analyse_predictions(self.predictions(),self.conditions,questions=self.questions,expected_pairs=self.pairs,
                                   model=self.provider.model,bootstrap_reps=bootstrap_reps,bootstrap_seed=bootstrap_seed)
    analyze=analyse
    def export_batches(self,directory=None,*,batch_size=5000,max_requests=None,retry_errors=False):
        """Write provider-native JSONL requests; no submission or charges.

        Re-exporting uncollected requests can duplicate paid inference if you submit
        them twice. Keep a remote batch ledger; do not mix sync and batch runs.
        """
        if not hasattr(self.provider,'batch_request'): raise ValueError('Provider does not support batch exchange')
        if type(batch_size) is not int or not 1<=batch_size<=50000: raise ValueError('batch_size must be 1..50000')
        if max_requests is not None and (type(max_requests) is not int or max_requests<0): raise ValueError('Invalid max_requests')
        self.prepare(); p=Path(directory or self.output_dir/'batch_inputs'); p.mkdir(parents=True,exist_ok=True)
        if list(p.glob('batch_*.jsonl')): raise FileExistsError('Batch files already exist. Use a new directory to avoid overwriting submitted requests.')
        paths=[]; f=None
        try:
            for i,r in enumerate(self.storage.pending(retry_errors,max_requests)):
                if i%batch_size==0:
                    if f: f.close()
                    path=p/f'batch_{len(paths):04d}.jsonl'; paths.append(path); f=path.open('x',encoding='utf-8')
                f.write(dumps(self.provider.batch_request(r['id'],r['system'],r['user']))+'\n')
        finally:
            if f: f.close()
        return paths
    def import_batch_results(self,source):
        """Import provider-native JSONL output in any order; successes are idempotent."""
        if not hasattr(self.provider,'decode_batch'): raise ValueError('Provider does not support batch exchange')
        self.prepare(); n=0
        for row in read_records(source):
            r=self.storage.request(row['custom_id'])
            try: completion=self.provider.decode_batch(row)
            except (ValueError,KeyError,TypeError) as e: n+=self._record(r,error=e)
            else: n+=self._record(r,completion)
        return {'new_or_recovered':n,**self.status()}
