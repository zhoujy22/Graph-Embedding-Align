"""Join by exact RTL or conservative whitespace-only lexical normalization."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Keep comments, strings, escaped identifiers and multi-character operators intact.
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\\[^\s]+|//[^\n]*|/\*[\s\S]*?\*/|[a-zA-Z_$][\w$]*|\d[\w\']*|===|!==|>>>|<<<|==|!=|<=|>=|&&|\|\||<<|>>|\*\*|~\^|\^~|~&|~\||\+:|-:|\+\+|--|\+=|-=|\*=|/=|::|->|=>|\S')


def digest(text): return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    # Macro/directive semantics can depend on whitespace/newlines: exact matching only.
    if '`' in text: return None
    return digest(json.dumps(TOKEN.findall(text), ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/processed/hierrtl.jsonl')
    p.add_argument('--labels', default='data/raw/deeprtl')
    p.add_argument('--output', default='data/processed/deeprtl_matched')
    a = p.parse_args()
    root=Path(a.labels); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()]
    exact, norm = defaultdict(list), defaultdict(list)
    splits=defaultdict(set)
    for i,r in enumerate(rows):
        code=Path(r['rtl_path']).read_bytes().decode('utf-8')
        exact[digest(code)].append(i)
        key=normalized(code)
        if key: norm[key].append(i)
        splits[key or digest(code)].add(r['split'])
    cross_split={i for key,ids in norm.items() if len(splits[key])>1 for i in ids}
    candidates={task:defaultdict(dict) for task in ('task1','task2')}
    report={'revision':(root/'REVISION').read_text().strip(), 'tasks':{},
            'cross_split_normalized_designs_excluded':len(cross_split)}
    specs=[('task1','train_data_functional_description.json','Generate a simple yet accurate functional description for the given Verilog code.'),
           ('task2','train_data_specification.json','Generate a detailed logical functional description for the given Verilog code.')]
    for task,file,instruction in specs:
        source=json.loads((root/file).read_text()); stats=Counter()
        for index,r in enumerate(source):
            if r.get('instruction') != instruction: stats['non_understanding_rows_skipped']+=1; continue
            stats['understanding_rows']+=1
            answer=r.get('output','').strip()
            if not answer: stats['empty_answers']+=1; continue
            code=r['input']; ids=exact.get(digest(code),[]); method='exact'
            if not ids:
                ids=norm.get(normalized(code),[]); method='whitespace_tokens'
            for i in ids:
                if i in cross_split: continue
                # Multiple differing labels are ambiguous; exclude instead of choosing silently.
                current=candidates[task][i].get(answer)
                if current is None or method=='exact':
                    candidates[task][i][answer]={'file':file,'row_index':index,'match':method,
                                                'rtl_sha256':digest(code)}
        accepted={i:next(iter(v.items())) for i,v in candidates[task].items() if len(v)==1}
        stats['conflicting_designs_excluded']=sum(len(v)>1 for v in candidates[task].values())
        stats['matched_designs']=len(accepted)
        stats.update(Counter('match_'+v[1]['match'] for v in accepted.values()))
        report['tasks'][task]={'counts':dict(stats),'splits':dict(Counter(rows[i]['split'] for i in accepted)),
                               'sources':dict(Counter(rows[i]['source'] for i in accepted))}
        candidates[task]=accepted
    both=set(candidates['task1']) & set(candidates['task2'])
    for name,ids in [('task1',set(candidates['task1'])),('task2',set(candidates['task2'])),('both',both)]:
        with (out/f'{name}.jsonl').open('w') as f:
            for i in sorted(ids):
                r=dict(rows[i]); evidence={}
                for task in ('task1','task2'):
                    if i in candidates[task]:
                        answer, provenance=candidates[task][i]; r[task]=answer; evidence[task]=provenance
                r['text_provenance']={'dataset':'liuyi2000/deeprtl_finetuning_dataset',
                                      'revision':report['revision'],'labels':evidence,
                                      'quality':'upstream_annotation_not_manually_reviewed'}
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
    report['both_tasks']={'designs':len(both),'splits':dict(Counter(rows[i]['split'] for i in both))}
    report['source_sha256']={file:hashlib.sha256((root/file).read_bytes()).hexdigest() for _,file,_ in specs}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
