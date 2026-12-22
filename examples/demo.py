"""Fictional data and deliberately order-sensitive fake model. No network calls."""
import hashlib
import json
from pathlib import Path
from persona_stability import StabilityExperiment, CallableProvider

HERE=Path(__file__).resolve().parent

def fictional_model(system,user):
    # Hashing is only a toy stand-in, not a model of human behaviour.
    choices=['A','B','C'] if 'Which local service' in user else ['1','2','3','4','5']
    h=int(hashlib.sha256(user.encode()).hexdigest(),16)
    return json.dumps({'response_code':choices[h%len(choices)]})

def main():
    experiment=StabilityExperiment(HERE/'personas.csv',HERE/'questions.json',CallableProvider('fictional-demo-v1',fictional_model),
                                  human_responses=HERE/'human_responses.csv',output_dir=HERE/'demo_run',seed=42)
    experiment.configure(shuffles=5,removal_levels=[1,2,3],removal_repetitions=4,repeats=2,no_persona=True)
    print(experiment.plan()); print(experiment.run(confirm=True))
    results=experiment.analyse(bootstrap_reps=100)
    results.summary(); results.export(HERE/'demo_run'/'report'); experiment.export_predictions()
    try: results.plot(HERE/'demo_run'/'report')
    except ImportError: print('Optional plotting dependency not installed; CSV report is complete.')
    return results

if __name__=='__main__': main()
