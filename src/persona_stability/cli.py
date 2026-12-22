"""Offline CLI for analysing externally generated predictions."""
import argparse
import json
from pathlib import Path
from .design import read_records,load_questions
from .metrics import analyse_predictions

def main():
    parser=argparse.ArgumentParser(description='Persona Stability offline analysis (no API calls)')
    parser.add_argument('predictions',help='CSV, JSON or JSONL with one model')
    parser.add_argument('conditions',help='JSON list of conditions or a package manifest')
    parser.add_argument('--questions',help='Question JSON, for ordinal evaluation and code checks')
    parser.add_argument('--output',default='stability_report')
    parser.add_argument('--bootstrap',type=int,default=0)
    parser.add_argument('--plots',action='store_true')
    args=parser.parse_args()
    conditions=json.loads(Path(args.conditions).read_text(encoding='utf-8'))
    if isinstance(conditions,dict): conditions=conditions['conditions']
    results=analyse_predictions(read_records(args.predictions),conditions,questions=load_questions(args.questions) if args.questions else None,bootstrap_reps=args.bootstrap)
    results.summary(); results.export(args.output)
    if args.plots: results.plot(args.output)
