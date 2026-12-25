"""Compare changed-register embeddings without loading Qwen or using PPA labels."""
import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from circuit_repr.cones import load_cones, register_endpoints, FrozenConeCache
from circuit_repr.group_model import FORMAT, read_groups, register_versions, within_design_contrast
from circuit_repr.model import GraphEncoder


def changed_cones(rows):
    samples, skipped = [], []
    for row in rows:
        versions = defaultdict(dict)
        expected = None
        for m in row['members']:
            data = load_cones(m)
            endpoints = register_endpoints(m, data)
            if expected is not None and set(endpoints) != expected:
                raise ValueError(f"Register mismatch in {row['id']}")
            expected = set(endpoints)
            for name, i in endpoints.items():
                c = data['cones'][i]
                versions[name].setdefault(c['key'], (m['id'], c))
        before = len(samples)
        for name, implementations in versions.items():
            if len(implementations) < 2:
                continue
            for mid, cone in implementations.values():
                samples.append((row['id'], row['design_group'], name, mid, cone))
        if len(samples) == before:
            skipped.append(row['id'])
    if len({s[1] for s in samples}) < 2:
        raise ValueError('Need changed register cones from at least two validation families')
    return samples, skipped


def hit_probability(total, positives, k):
    # Probability of at least one match when choosing k items without replacement.
    k = min(k, total)
    return 1 - comb(total - positives, k) / comb(total, k)


def evaluate(vectors, samples):
    x = vectors.detach().cpu().double()
    if not torch.isfinite(x).all() or (x.norm(dim=1) < 1e-12).any():
        raise ValueError('Nonfinite or zero embeddings: cosine is undefined')
    z = nn.functional.normalize(x, dim=1)
    sim = (z @ z.T).clamp(-1, 1)
    per_endpoint = defaultdict(list)
    for i, (gid, family, endpoint, mid, _) in enumerate(samples):
        pos = [j for j, s in enumerate(samples) if j != i and (s[0],s[2]) == (gid,endpoint)]
        cross = [j for j, s in enumerate(samples) if s[1] != family]
        p, c = sim[i,pos], sim[i,cross]
        best = p.max()
        above = int((c > best + 1e-8).sum())
        tied_pos = int(((p - best).abs() <= 1e-8).sum())
        tied = tied_pos + int(((c - best).abs() <= 1e-8).sum())
        values = dict(positive=p.mean().item(), cross_family=c.mean().item(),
                      gap=(p.mean()-c.mean()).item())
        for k in [1,5]:
            values[f'hit@{k}'] = hit_probability(tied, tied_pos, max(0,k-above))
            values[f'random@{k}'] = hit_probability(len(pos)+len(cross),len(pos),k)
        per_endpoint[gid,endpoint].append(values)
    def average(items):
        return {key:mean(item[key] for item in items) for key in items[0]}
    per_design = defaultdict(list)
    for (gid, _), queries in per_endpoint.items():
        per_design[gid].append(average(queries))
    designs = {gid:average(values) for gid,values in per_design.items()}
    return dict(macro=average(list(designs.values())), per_design=designs)


@torch.inference_mode()
def run(path, rows, samples, device, within_design=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('group_format') != FORMAT:
        raise ValueError(f'{path}: expected a cone group checkpoint')
    for field in ['graph_schema','vocabulary_sha256']:
        if state[field] != rows[0][field]:
            raise ValueError(f'{path}: {field} mismatch')
    encoder = GraphEncoder(**state['encoder_config'])
    encoder.load_state_dict(state['encoder'])
    encoder.requires_grad_(False).eval().to(device)
    cache = FrozenConeCache()
    g = torch.stack([cache.encode(s[-1], encoder, device) for s in samples])
    h = g.shape[-1]
    def project(name):
        head = nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Linear(h,h))
        prefix = name + '_head.'
        head.load_state_dict({k[len(prefix):]:v for k,v in state['heads'].items() if k.startswith(prefix)})
        return head.eval().to(device)
    function_head = project('function')
    f, s = function_head(g), project('implementation')(g)
    config = state['config']
    result = dict(checkpoint=str(path), epoch=state['epoch'], stage=config['stage'],
                  mode=config.get('consistency_mode','global'), weight=config['consistency_weight'],
                  connectivity_only=config.get('connectivity_only',False), spaces={})
    print(f"{path}  epoch={state['epoch']}  {result['mode']}  weight={result['weight']}")
    for name, vectors in [('gnn',g),('function',f),('implementation',s),('f+s',f+s)]:
        report = evaluate(vectors, samples)
        result['spaces'][name] = report
        print(f"{name:16} " + '  '.join(f'{k}={v:.6f}' for k,v in report['macro'].items()))
    if within_design:
        margins = {}
        for row in rows:
            shared = []
            for member in row['members']:
                data = load_cones(member)
                g = torch.stack([cache.encode(c, encoder, device) for c in data['cones']])
                shared.append((function_head(g), data))
            endpoints = register_versions(shared, row['members'])
            if endpoints:
                _, count, margin = within_design_contrast(endpoints, config.get('temperature', .07))
                if count:
                    margins[row['id']] = margin.item()
        result['within_design'] = dict(covered=len(margins), total=len(rows),
                                       function_margin=mean(margins.values()) if margins else None)
        print('within_design', result['within_design'])
        result['within_design']['per_design_margin'] = margins
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--checkpoints', nargs='+', required=True, type=Path)
    p.add_argument('--within-design', action='store_true', help='Also compare best positive vs closest other register')
    p.add_argument('--device', default='cpu')
    p.add_argument('--split', choices=['train','validation','test'], default='validation')
    p.add_argument('--output', type=Path, default=Path('outputs/cone_eval/metrics.json'))
    a = p.parse_args()
    for path in a.checkpoints:
        if not path.is_file():
            p.error(f'Missing checkpoint {path}. Check paths with find outputs -name model.pt')
    rows = read_groups(a.data, a.split)
    samples, skipped = changed_cones(rows)
    report = dict(split=a.split, groups=len(rows), evaluated_groups=len(rows)-len(skipped),
                  skipped_no_changed_register=skipped, unique_cone_versions=len(samples),
                  changed_endpoints=len({(s[0],s[2]) for s in samples}),
                  protocol='FP32 encoder and heads. Other families are unverified distractors. '
                           'Exclude self and other endpoints in same family. Uniform random tie breaking '
                           'within 1e-8 of best positive. Macro average queries, endpoints, designs.')
    print(json.dumps(report), flush=True)
    report['results'] = [run(path,rows,samples,a.device,a.within_design) for path in a.checkpoints]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(a.output)


if __name__ == '__main__':
    main()
