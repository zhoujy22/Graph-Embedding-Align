"""Macro evaluation of whole-group rankings; export text predictions for BLEU/ROUGE."""
import argparse
import json
from pathlib import Path
from circuit_repr.group_model import read_groups
from circuit_repr.ranking import OBJECTIVES


def order_map(tiers, ids):
    flat=[x for tier in tiers for x in tier]
    if not tiers or any(not t for t in tiers) or len(flat)!=len(ids) or set(flat)!=set(ids):raise ValueError('Ranking must contain every group member exactly once')
    return {x:i for i,tier in enumerate(tiers) for x in tier}


def evaluate(rows,predictions):
    expected={r['id'] for r in rows};seen=set();index={}
    for p in predictions:
        if p['id'] in seen or p['id'] not in expected:raise ValueError('Duplicate or unexpected prediction')
        seen.add(p['id']);index[p['id']]=p
    report=dict(expected=len(rows),received=len(index),missing=len(rows)-len(index),metrics={})
    for k in OBJECTIVES:
        exact=accuracy=concordance=0.;invalid=0;strict_groups=0
        for r in rows:
            ids=[m['id'] for m in r['members']]
            truth=order_map([[ids[i] for i in t] for t in r['target_tiers'][k]],ids)
            try:pred=order_map(index[r['id']]['rankings'][k],ids)
            except (KeyError,ValueError,TypeError):pred=None;invalid+=1
            pairs=[(a,b) for i,a in enumerate(ids) for b in ids[i+1:]]
            sign=lambda v:(v>0)-(v<0)
            correct=lambda a,b:pred is not None and sign(pred[a]-pred[b])==sign(truth[a]-truth[b])
            accuracy+=sum(correct(a,b) for a,b in pairs)/len(pairs)
            exact+=bool(pred is not None and all(correct(a,b) for a,b in pairs))
            strict=[(a,b) for a,b in pairs if truth[a]!=truth[b]]
            if strict:concordance+=sum(correct(a,b) for a,b in strict)/len(strict);strict_groups+=1
        report['metrics'][k]=dict(group_exact_accuracy=exact/len(rows),group_macro_relation_accuracy=accuracy/len(rows),
            group_macro_strict_order_accuracy=concordance/strict_groups if strict_groups else None,
            strict_groups=strict_groups,invalid_or_missing=invalid)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--split',default='test',choices=['train','validation','test']);p.add_argument('--output',required=True)
    p.add_argument('--text-output-dir');a=p.parse_args()
    rows=read_groups(a.data,a.split)
    if not rows:raise ValueError('Empty split')
    preds=[json.loads(s) for s in Path(a.predictions).read_text().splitlines() if s.strip()]
    result=evaluate(rows,preds);Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    if a.text_output_dir:
        out=Path(a.text_output_dir);out.mkdir(parents=True,exist_ok=True)
        expected={r['id']:{m['id'] for m in r['members']} for r in rows}
        for task,key in [('task1','function'),('task2','implementation')]:
            records=[]
            for r in preds:
                members=r['members']
                if len(members)!=len(expected[r['id']]) or {m['id'] for m in members}!=expected[r['id']]:raise ValueError('Invalid description members')
                records.extend(dict(id=m['id'],task=task,prediction=m[key]) for m in members)
            (out/(task+'_predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))

if __name__=='__main__':main()
