"""Generate descriptions and full per-objective rankings, without reading targets."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .model import GraphEncoder
from .group_model import FORMAT, GroupCircuitLM, read_groups
from .ranking import OBJECTIVES, tiers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True)
    p.add_argument('--split',choices=['train','validation','test'],default='test');p.add_argument('--device',default='cpu')
    p.add_argument('--output',required=True);p.add_argument('--max-length',type=int,default=1024)
    p.add_argument('--max-new-tokens',type=int,default=256);p.add_argument('--tie-threshold',type=float,default=0.)
    a=p.parse_args();root=Path(a.checkpoint).resolve().parent
    if a.tie_threshold<0:raise ValueError('Negative score tie threshold')
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if state.get('group_format')!=FORMAT:raise ValueError('Not a group checkpoint')
    encoder=GraphEncoder(**state['encoder_config']);encoder.load_state_dict(state['encoder'])
    decoder=AutoModelForCausalLM.from_pretrained(root/'llm' if state['config']['stage']=='finetune' else state['config']['model'])
    decoder.config.use_cache=True
    tok=AutoTokenizer.from_pretrained(root/'tokenizer')
    model=GroupCircuitLM(encoder,decoder,connectivity_only=state['config'].get('connectivity_only',False));model.load_state_dict(state['heads'],strict=False);model.to(a.device).eval()
    rows=read_groups(a.data,a.split)
    if not rows:raise ValueError('Empty inference split')
    for row in rows:
        if any(row[k]!=state[k] for k in ('graph_schema','vocabulary_sha256')):raise ValueError('Dataset contract mismatch')
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    with open(a.output,'w') as f:
        for row in rows:
            # Explicit whitelist: targets, function and implementation references never enter predict.
            inputs={k:row[k] for k in ('id','clock_period_ns')}
            inputs['members']=[{k:v for k,v in m.items() if k in ('id','graph_path','cone_path','vocabulary_size','x','edge_index')} for m in row['members']]
            descriptions,scores=model.predict(inputs,tok,a.device,a.max_length,a.max_new_tokens)
            ids=[m['id'] for m in row['members']]
            result=dict(id=row['id'],members=descriptions,score_tie_threshold=a.tie_threshold,
                scores={k:{mid:float(scores[i,j]) for i,mid in enumerate(ids)} for j,k in enumerate(OBJECTIVES)},
                rankings={k:[[ids[i] for i in tier] for tier in tiers(scores[:,j].tolist(),absolute=a.tie_threshold)] for j,k in enumerate(OBJECTIVES)})
            f.write(json.dumps(result)+'\n');f.flush()

if __name__=='__main__':main()
