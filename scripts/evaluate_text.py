"""Task 1/2 metrics. API calls require explicit --api-metrics selection."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from circuit_repr.data import answer_for
from circuit_repr.eval_config import make_clients
from circuit_repr.text_metrics import lexical_scores, api_score, SOURCE_REVISION


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--predictions',required=True)
    p.add_argument('--task',choices=['task1','task2'],required=True)
    p.add_argument('--split',choices=['validation','test'],default='test')
    p.add_argument('--output',required=True)
    p.add_argument('--api-metrics',nargs='*',choices=['embedding_similarity','gpt_score'],default=[])
    p.add_argument('--embedding-model',default='text-embedding-ada-002')
    p.add_argument('--judge-env-file',default='.env.gpt-score')
    p.add_argument('--judge-model',default='gpt-4o-mini')
    p.add_argument('--cache-dir',default='outputs/text_eval_cache')
    p.add_argument('--allow-missing',action='store_true')
    a=p.parse_args()
    # Evaluation only needs IDs, split and text, so graph files need not be present.
    refs={}
    for line in Path(a.data).read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if r['split'] != a.split: continue
        if r['id'] in refs: raise ValueError('Duplicate reference ID')
        refs[r['id']]=answer_for(r,a.task)
    if not refs: raise ValueError('No references in selected split')
    preds={}
    for line in Path(a.predictions).read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if r['id'] not in refs or r['id'] in preds or r.get('task')!=a.task:
            raise ValueError('Unknown/duplicate prediction ID or incorrect task')
        if not isinstance(r.get('prediction'),str): raise ValueError('Prediction must be text')
        preds[r['id']]=r['prediction']
    missing=set(refs)-set(preds)
    if missing and not a.allow_missing: raise ValueError(f'{len(missing)} missing predictions; use --allow-missing to score as empty')
    clients=make_clients(a.api_metrics,a.judge_env_file) if a.api_metrics else {}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    per_sample=[]
    for id,reference in refs.items():
        prediction=preds.get(id,'')
        scores=lexical_scores(reference,prediction)
        errors={}
        for kind in a.api_metrics:
            model=a.embedding_model if kind=='embedding_similarity' else a.judge_model
            if not prediction.strip(): scores[kind]=0.; continue
            try: scores[kind]=api_score(clients[kind],kind,model,reference,prediction,a.cache_dir,a.task)
            except Exception as e:
                scores[kind]=None
                # Error class only: never write service error bodies or credentials.
                errors[kind]=type(e).__name__
        per_sample.append({'id':id,'scores':scores,'errors':errors,'missing':id in missing,'empty':not prediction.strip()})
    metrics={}
    for k in ['bleu','rouge1','rouge2','rougeL']+a.api_metrics:
        vals=[r['scores'][k] for r in per_sample if r['scores'][k] is not None]
        metrics[k]={'mean':sum(vals)/len(vals) if vals else None,'scored':len(vals),
                    'failed':len(refs)-len(vals),'coverage':len(vals)/len(refs)}
    report={'task':a.task,'split':a.split,'expected':len(refs),'received':len(preds),
            'missing':len(missing),'empty':sum(r['empty'] for r in per_sample),'metrics':metrics,
            'protocol':{'upstream_revision':SOURCE_REVISION,'bleu':'mean sentence BLEU-4; nltk word_tokenize; smoothing method1',
                        'rouge':'mean ROUGE-1/2/L F1; use_stemmer=True','low_score_filter':False,
                        'per_sample_rounding':False,'empty_prediction_score':0,
                        'embedding_model':a.embedding_model if 'embedding_similarity' in a.api_metrics else None,
                        'judge_model':a.judge_model if 'gpt_score' in a.api_metrics else None,
                        'api_endpoints':{k:str(v.base_url) for k,v in clients.items()},
                        'judge_temperature':0,'api_failure_policy':'null; excluded from mean; report coverage'},
            'versions':{n:importlib.metadata.version(n) for n in ['nltk','rouge-score']}}
    out.write_text(json.dumps(report,indent=2)+'\n')
    out.with_suffix('.samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in per_sample))
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
