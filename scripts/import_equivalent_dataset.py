"""Import pipeline export as portable text and whole-equivalence-group manifests."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import random
from circuit_repr.cones import extract_cones
from circuit_repr.ranking import OBJECTIVES, tiers, tier_ranks


def read(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def import_dataset(source,out,pretrain_vocabulary,validation_families=0,test_families=0,split_seed=42):
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('Use a fresh output directory')
    vocab=json.loads((source/'vocabulary.json').read_text())
    if vocab!=json.loads(Path(pretrain_vocabulary).read_text()):raise ValueError('Vocabulary differs from GNN pretraining vocabulary')
    if sorted(vocab.values())!=list(range(len(vocab))):raise ValueError('Invalid vocabulary')
    vhash=hashlib.sha256(json.dumps(vocab,sort_keys=True).encode()).hexdigest()
    tol=json.loads((source/'tolerances.json').read_text())
    if not tol.get('reviewed'):raise ValueError('Ranking tolerances must be reviewed')
    def artifact(name):
        p=(source/name).resolve()
        if source not in p.parents or not p.is_file():raise ValueError('Missing/escaping export path: '+name)
        return p
    def split_rows(name):
        root_file=source/(name+'.jsonl')
        split_files=[source/s/(name+'.jsonl') for s in ('train','validation','test')]
        if root_file.exists():
            if any(p.exists() for p in split_files):raise ValueError('Mixed root and split tables')
            return read(root_file)
        if not any(p.exists() for p in split_files):raise ValueError('Missing '+name+' table')
        result=[]
        for split,path in zip(('train','validation','test'),split_files):
            if path.exists():
                part=read(path)
                if any(r.get('split')!=split for r in part):raise ValueError('Folder/split mismatch: '+str(path))
                result.extend(part)
        return result
    rows=split_rows('records');index={};families={};schemas=set()
    for r in rows:
        if r['id'] in index:raise ValueError('Duplicate record ID')
        split=r['split'];family=r['design_group']
        if split not in ('train','validation','test'):raise ValueError('Invalid split')
        if families.setdefault(family,split)!=split:raise ValueError('Family crosses splits')
        if r['vocabulary_size']!=len(vocab) or r['input_dim']!=len(vocab)+1:raise ValueError('Feature dimensions differ')
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in ('task1','task2')):raise ValueError('Missing description')
        schemas.add(r.get('graph_schema','legacy_unspecified'));index[r['id']]=r;artifact(r['graph_path'])
    if len(schemas)!=1:raise ValueError('Empty export or mixed graph schemas')
    def graph_record(r):
        return dict(id=r['id'],graph_path=os.path.relpath(artifact(r['graph_path']),out),vocabulary_size=len(vocab),task2=r['task2'])
    # Upstream groups are per register/cone. Merge all variants of the same
    # original design before ranking. Cone slack uses different endpoints across
    # these groups and is deliberately excluded from whole-design objectives.
    merged={};source_groups=set()
    for g in split_rows('ranking_groups'):
        if g['id'] in source_groups:raise ValueError('Duplicate source group')
        source_groups.add(g['id'])
        baseline_ids={index[m['id']]['baseline_id'] for m in g['members']}
        if len(baseline_ids)!=1:raise ValueError('Group mixes original designs')
        baseline=next(iter(baseline_ids))
        item=merged.setdefault(baseline,dict(id=baseline,design_group=g['design_group'],split=g['split'],sdc_path=g['sdc_path'],members={}))
        if any(item[k]!=g[k] for k in ('design_group','split')) or artifact(item['sdc_path']).read_bytes()!=artifact(g['sdc_path']).read_bytes():
            raise ValueError('Original design has inconsistent split/family/constraints')
        for m in g['members']:
            old=item['members'].get(m['id'])
            if old and any(old['metrics'][k]!=m['metrics'][k] for k in OBJECTIVES):raise ValueError('Inconsistent repeated measurement')
            item['members'][m['id']]=m
    groups=[];seen=set();used=set()
    for item in merged.values():
        g=dict(item);g['members']=list(item['members'].values())
        unique=[];fingerprints=set()
        for m in g['members']:
            fingerprint=index[m['id']]['graph_fingerprint']
            if fingerprint not in fingerprints:unique.append(m);fingerprints.add(fingerprint)
        g['members']=unique
        if g['id'] in seen:raise ValueError('Duplicate group ID')
        seen.add(g['id']);members=g['members'];rs=[index[m['id']] for m in members]
        if len(rs)<2 or len({r['id'] for r in rs})!=len(rs):raise ValueError('Need >=2 unique variants')
        if len({r['baseline_id'] for r in rs})!=1:raise ValueError('Group mixes original designs')
        if len({r['graph_fingerprint'] for r in rs})!=len(rs):raise ValueError('Duplicate graph fingerprint')
        if any(r['split']!=g['split'] or r['design_group']!=g['design_group'] for r in rs):raise ValueError('Group split/family mismatch')
        if len({r['task1'] for r in rs})!=1:raise ValueError('Function descriptions differ within equivalent group')
        sdc=artifact(g['sdc_path']).read_text()
        clocks=re.findall(r'^\s*create_clock\b[^\n]*?-period\s+([\d.eE+-]+)',sdc,re.M)
        if len(clocks)!=1:raise ValueError('Expected one explicit numeric SDC clock period')
        period=float(clocks[0])
        if not math.isfinite(period) or period<=0:raise ValueError('Invalid period')
        targets={};orders={}
        for objective,direction in OBJECTIVES.items():
            t=tol['metrics'][objective]
            order=tiers([m['metrics'][objective] for m in members],direction,t['absolute'],t['relative'])
            orders[objective]=order;targets[objective]=tier_ranks(order,len(members))
        groups.append(dict(id=g['id'],design_group=g['design_group'],split=g['split'],members=[graph_record(r) for r in rs],
            function=rs[0]['task1'],clock_period_ns=period,target_ranks=targets,target_tiers=orders,
            graph_schema=next(iter(schemas)),vocabulary_sha256=vhash))
        used.update(r['id'] for r in rs)
    if not groups:raise ValueError('No equivalence groups')
    text_rows=[dict(id=r['id'],design_group=r['design_group'],split=r['split'],task1=r['task1'],
                   graph_schema=next(iter(schemas)),vocabulary_sha256=vhash,**{k:v for k,v in graph_record(r).items() if k!='id'}) for r in rows if r['id'] in used]
    cone_data={}
    for r in text_rows:
        original=index[r['id']]
        netlist=artifact(str(Path(original['graph_path']).parent/'design_yosys_netlist.json'))
        cone_data[r['id']]=extract_cones(json.loads(netlist.read_text()),vocab)
    if min(validation_families,test_families)<0:raise ValueError('Negative holdout count')
    if validation_families or test_families:
        if {g['split'] for g in groups}!={'train'}:raise ValueError('Explicit resplit only supports all-train exports')
        families=sorted({g['design_group'] for g in groups});random.Random(split_seed).shuffle(families)
        if validation_families+test_families>=len(families):raise ValueError('Holdout leaves no train families')
        assignment={f:('validation' if i<validation_families else 'test' if i<validation_families+test_families else 'train') for i,f in enumerate(families)}
        for r in groups+text_rows:r['split']=assignment[r['design_group']]
    split_record=dict(mode='resplit' if validation_families or test_families else 'preserved',
        families={g['design_group']:g['split'] for g in groups})
    if validation_families or test_families:
        split_record['seed']=split_seed
    elif (source/'split_manifest.json').exists():
        upstream=json.loads((source/'split_manifest.json').read_text())
        if any(upstream.get('families',{}).get(f)!=split for f,split in split_record['families'].items()):
            raise ValueError('Source split_manifest disagrees with record/group splits')
        split_record['source_manifest']=upstream
    out.mkdir(parents=True)
    (out/'cones').mkdir()
    cone_paths={}
    for i,(mid,data) in enumerate(cone_data.items()):
        path='cones/'+str(i)+'.json';(out/path).write_text(json.dumps(data));cone_paths[mid]=path
    for r in text_rows:r['cone_path']=cone_paths[r['id']]
    for g in groups:
        for m in g['members']:m['cone_path']=cone_paths[m['id']]
    (out/'split_manifest.json').write_text(json.dumps(split_record,indent=2))
    for name,records in [('text.jsonl',text_rows),('groups.jsonl',groups)]:
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    report=dict(records=len(text_rows),groups=len(groups),graph_schema=next(iter(schemas)),vocabulary_sha256=vhash,
        splits={s:dict(records=sum(r['split']==s for r in text_rows),groups=sum(r['split']==s for r in groups)) for s in ('train','validation','test')},
        protocol='Per objective: complete-link tolerance tiers, average positional ranks, ListNet targets. No raw PPA in model input. Keep artifact tree with relative paths.')
    (out/'report.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--export',required=True);p.add_argument('--out',required=True);p.add_argument('--pretrain-vocabulary',required=True)
    p.add_argument('--validation-families',type=int,default=0);p.add_argument('--test-families',type=int,default=0);p.add_argument('--split-seed',type=int,default=42)
    a=p.parse_args();print(json.dumps(import_dataset(a.export,a.out,a.pretrain_vocabulary,a.validation_families,a.test_families,a.split_seed),indent=2))
