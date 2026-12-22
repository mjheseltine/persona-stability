import json
import tempfile
import unittest
from pathlib import Path
from persona_stability import *

P=[{'persona_id':'p1','a':'one','b':'two','c':'three'},{'persona_id':'p2','a':'four','b':'five','c':'six'}]
Q=[{'question_id':'q','question':'Example?','options':{'1':'low','3':'middle','9':'high'},'ordinal':True}]

class DesignTests(unittest.TestCase):
    def test_paper_design(self):
        attrs=tuple('abcdefghij'); c=generate_conditions(attrs,seed=42,no_persona=True,subsets={'demographics_only':attrs[:6],'politics_only':attrs[6:]})
        self.assertEqual(len(c),65); self.assertEqual(c,generate_conditions(attrs,seed=42,no_persona=True,subsets={'demographics_only':attrs[:6],'politics_only':attrs[6:]}))
        orders=[x.attributes for x in c if x.family=='shuffle']; self.assertEqual(len(set(orders)),10); self.assertNotIn(attrs,orders); self.assertNotIn(attrs[::-1],orders)
        for x in c:
            if x.family=='removal': self.assertEqual(len(x.removed),x.n_removed); self.assertEqual(tuple(a for a in attrs if a not in x.removed),x.attributes)
    def test_small_design_caps(self):
        c=generate_conditions(['a','b'],shuffles=100,removal_levels=[1,2],removal_repetitions=100)
        self.assertEqual(sum(x.family=='shuffle' for x in c),0); self.assertEqual(sum(x.family=='removal' for x in c),3)
    def test_invalid_level(self):
        with self.assertRaises(ValueError): generate_conditions(['a'],removal_levels=[2])
    def test_parse(self):
        self.assertEqual(parse_response('{"response_code": 1}',{'1':'x'}),('1',None))
        for raw in ('answer 1','{"response_code":"2"}','{"response_code":true}','{"response_code":"1","extra":1}'):
            self.assertIsNotNone(parse_response(raw,{'1':'x'})[1])
    def test_prompt(self):
        q=load_questions(Q)['q']; t=PromptTemplate(); c=Condition('r','reversal',('b','a'))
        _,u=t.render(P[0],c,q); self.assertLess(u.index('b: two'),u.index('a: one')); self.assertNotIn('persona_id',u)

class MetricTests(unittest.TestCase):
    def test_known_transitions_and_ordinal(self):
        conditions=[Condition('full','full'),Condition('x','shuffle')]
        rows=[]
        for i,(a,b,h) in enumerate([('1','3','3'),('9','1','9'),('1','9','3'),('3','3','3')]):
            for c,v in [('full',a),('x',b)]: rows.append(dict(persona_id=str(i),question_id='q',condition=c,response_code=v,human_response=h,valid_output=True))
        r=analyse_predictions(rows,conditions,questions=load_questions(Q),bootstrap_reps=10); x=r.conditions[1]
        self.assertEqual(x['n_pairs'],4); self.assertEqual(x['stability'],.25); self.assertEqual(x['corrected'],1); self.assertEqual(x['spoiled'],1); self.assertEqual(x['wrong_to_wrong'],1); self.assertEqual(x['delta_accuracy'],0); self.assertEqual(x['delta_within_one'],-.25)
    def test_missing_invalid_and_no_humans(self):
        cs=[Condition('full','full'),Condition('x','shuffle'),Condition('y','shuffle')]
        rows=[dict(persona_id='p',question_id='q',condition=c,response_code='1',valid_output=v) for c,v in [('full',True),('x',False)]]
        r=analyse_predictions(rows,cs,expected_pairs=[('p','q'),('missing','q')]); self.assertEqual(r.metadata['expected'],6); self.assertEqual(r.conditions[1]['n_pairs'],0); self.assertIsNone(r.dimensions[0]['stability']); self.assertEqual(r.conditions[2]['missing'],2); self.assertIsNone(r.conditions[0]['accuracy'])
        with self.assertRaises(ValueError): analyse_predictions(rows+rows,cs)
    def test_macro_vs_pooled(self):
        cs=[Condition('full','full'),Condition('x','shuffle'),Condition('y','shuffle')]
        rows=[dict(persona_id=p,question_id='q',condition=c,response_code=v,valid_output=True) for p,c,v in [('1','full','1'),('2','full','1'),('1','x','1'),('1','y','2'),('2','y','2')]]
        r=analyse_predictions(rows,cs).dimensions[0]; self.assertEqual(r['stability'],.5); self.assertAlmostEqual(r['stability_pooled'],1/3)

class ExperimentTests(unittest.TestCase):
    def test_resume_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def f(s,u): calls.append(u); return '{"response_code":"1"}'
            def make(seed=42): return StabilityExperiment(P,Q,CallableProvider('fake',f),output_dir=d,seed=seed).configure(shuffles=1,removal_levels=[],leave_one_out=False,repeats=1)
            e=make(); self.assertEqual(e.plan()['requests'],8)
            with self.assertRaises(RuntimeError): e.run()
            e.run(confirm=True,max_requests=2); self.assertEqual(e.status()['recorded'],2)
            e=make(); e.run(confirm=True); self.assertEqual(len(calls),8); self.assertEqual(e.status()['valid'],8); self.assertEqual(e.analyse().dimensions[0]['stability'],1)
            self.assertTrue(e.export_predictions().exists()); self.assertTrue((e.analyse().export(Path(d)/'report')/'report.md').exists())
            with self.assertRaises(ValueError): make(43).prepare()
    def test_retry_only_api_errors(self):
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def f(s,u):
                calls.append(u)
                if len(calls)==1: raise RuntimeError('mock error')
                return 'bad' if len(calls)==2 else '{"response_code":"1"}'
            e=StabilityExperiment(P,Q,CallableProvider('fake',f),output_dir=d).configure(reversal=False,shuffles=0,leave_one_out=False,removal_levels=[])
            e.run(confirm=True,stop_on_error=False); self.assertEqual(e.status()['api_errors'],1)
            e.run(confirm=True,retry_errors=True); self.assertEqual(len(calls),3); self.assertEqual(e.status()['valid'],1)
    def test_batch_roundtrip(self):
        for provider in [OpenAIProvider('fake'),AnthropicProvider('fake')]:
            with self.subTest(provider=provider.name), tempfile.TemporaryDirectory() as d:
                e=StabilityExperiment(P,Q,provider,output_dir=d,human_responses=[{'persona_id':'p1','question_id':'q','human_response':'1'}]).configure(reversal=False,shuffles=0,leave_one_out=False,removal_levels=[])
                paths=e.export_batches(batch_size=1); self.assertEqual(len(paths),2)
                req=[json.loads(p.read_text()) for p in paths]; self.assertNotIn('human_response',json.dumps(req)); self.assertNotIn('persona_id',json.dumps(req))
                rows=[]
                for r in reversed(req):
                    if provider.name=='openai': rows.append({'custom_id':r['custom_id'],'response':{'status_code':200,'body':{'choices':[{'message':{'content':'{"response_code":"1"}'}}]}}})
                    else: rows.append({'custom_id':r['custom_id'],'result':{'type':'succeeded','message':{'content':[{'type':'text','text':'{"response_code":"1"}'}]}}})
                self.assertEqual(e.import_batch_results(rows)['valid'],2); self.assertEqual(e.import_batch_results(rows)['new_or_recovered'],0)
                with self.assertRaises(FileExistsError): e.export_batches()
    def test_eligible_only(self):
        with tempfile.TemporaryDirectory() as d:
            e=StabilityExperiment(P,Q,CallableProvider('fake',lambda s,u:'{"response_code":"1"}'),output_dir=d,eligible_only=True,human_responses=[{'persona_id':'p1','question_id':'q','human_response':'1'}]).configure(reversal=False,shuffles=0,leave_one_out=False,removal_levels=[])
            self.assertEqual(e.plan()['requests'],1); e.run(confirm=True); self.assertEqual(e.analyse().conditions[0]['accuracy'],1)

if __name__=='__main__': unittest.main()
