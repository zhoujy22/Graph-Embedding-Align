import math
import hashlib
import json
from pathlib import Path
import torch
import numpy as np

PROMPTS = {"task1": "Describe the functionality of this circuit.",
           "task2": "Describe the implementation details of this circuit.",
           "task3": "Predict this circuit's PPA under the HierRTL dataset implementation conditions. "
                    "Return only JSON with numeric fields area_um2, power_mw, wns_ns, tns_ns."}

PPA_KEYS = ('area_um2', 'power_mw', 'wns_ns', 'tns_ns')


def answer_for(row, task):
    if task == 'task3':
        values = row.get('raw_targets')
        if not isinstance(values, list) or len(values) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError(f"{row['id']}: task3 requires four finite raw PPA targets")
        return json.dumps(dict(zip(PPA_KEYS, values)), separators=(',', ':'), allow_nan=False)
    answer = row.get(task)
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{row['id']}: missing real {task} text label")
    return answer


def split_for(group):
    value = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "train" if value < 80 else "validation" if value < 90 else "test"


def read_records(path, split=None):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    groups = {}
    for row in rows:
        assigned = row.get('split', split_for(row['design_group']))
        if assigned not in ('train', 'validation', 'test'):
            raise ValueError('Unknown split')
        if groups.setdefault(row['design_group'], assigned) != assigned:
            raise ValueError('Design group crosses splits')
        if 'graph_path' in row:
            if not Path(row['graph_path']).is_file(): raise ValueError('Missing NPZ graph')
            continue
        for key in ("id", "design_group", "x", "edge_index"):
            if key not in row:
                raise ValueError(f"Missing {key}; see docs/data_contract.md")
        if not row['x'] or not row['x'][0]:
            raise ValueError('Empty graph/features')
        if len(row['edge_index']) != 2 or len(row['edge_index'][0]) != len(row['edge_index'][1]):
            raise ValueError('edge_index must be [2, E]')
        if any(i < 0 or i >= len(row['x']) for side in row['edge_index'] for i in side):
            raise ValueError('Invalid edge endpoint')
        if len({len(x) for x in row['x']}) != 1:
            raise ValueError('Ragged features')
    return [r for r in rows if split is None or r.get('split', split_for(r['design_group'])) == split]


def graph(row, device):
    if 'graph_path' in row:
        with np.load(row['graph_path'], allow_pickle=False) as d:
            ids = d['node_token_id']
            if ids.size == 0 or ids.min() < 0 or ids.max() >= row['vocabulary_size']:
                raise ValueError('Invalid node tokens')
            x = np.concatenate([np.eye(row['vocabulary_size'], dtype=np.float32)[ids],
                                d['node_is_register'].astype(np.float32)[:, None]], axis=1)
            edges = d['edge_index'].copy()
        if edges.ndim != 2 or edges.shape[0] != 2 or (edges.size and (edges.min() < 0 or edges.max() >= len(x))):
            raise ValueError('Invalid NPZ edge indices')
        return torch.tensor(x, device=device), torch.tensor(edges, dtype=torch.long, device=device)
    x = torch.tensor(row['x'], dtype=torch.float32, device=device)
    if not torch.isfinite(x).all():
        raise ValueError('Non-finite features')
    return x, torch.tensor(row['edge_index'], dtype=torch.long, device=device)


def tokens(row, task, tokenizer, device, max_length=1024):
    answer = answer_for(row, task)
    prompt = tokenizer.encode(PROMPTS[task] + '\nAnswer:\n', add_special_tokens=False)
    target = tokenizer.encode(answer, add_special_tokens=False)
    budget = max_length - len(prompt) - 1
    if budget < 1 or (task == 'task3' and len(target) > budget):
        raise ValueError('Answer would be truncated; increase max_length')
    target = target[:budget] + [tokenizer.eos_token_id]
    ids = torch.tensor([prompt + target], device=device)
    labels = ids.clone()
    labels[:, :len(prompt)] = -100
    return ids, labels
