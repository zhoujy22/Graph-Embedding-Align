"""Evaluate strict JSON numeric outputs, reporting failures separately."""
import argparse
import json
import math
from pathlib import Path
from circuit_repr.data import read_records, answer_for, PPA_KEYS

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--predictions', required=True)
p.add_argument('--split', choices=['validation', 'test'], default='test')
a = p.parse_args()
truth = {r['id']: json.loads(answer_for(r, 'task3')) for r in read_records(a.data, a.split)}
preds = {}
for line in Path(a.predictions).read_text().splitlines():
    r = json.loads(line)
    if r['id'] in preds or r['id'] not in truth or r.get('task') != 'task3':
        raise ValueError('Duplicate/unknown ID or incorrect task')
    preds[r['id']] = r['prediction']
errors = {k: [] for k in PPA_KEYS}; invalid = 0
for key, target in truth.items():
    if key not in preds: continue
    try:
        values = json.loads(preds[key])
        if not isinstance(values, dict) or set(values) != set(PPA_KEYS): raise ValueError()
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in values.values()): raise ValueError()
        delta = {k: values[k] - target[k] for k in PPA_KEYS}
        if not all(math.isfinite(v) and math.isfinite(v*v) for v in delta.values()): raise ValueError()
    except (ValueError, TypeError, OverflowError):
        invalid += 1; continue
    for k in PPA_KEYS: errors[k].append(delta[k])
valid = len(errors[PPA_KEYS[0]])
print(json.dumps({'expected':len(truth), 'received':len(preds), 'missing':len(truth)-len(preds),
    'invalid':invalid, 'valid':valid, 'valid_fraction':valid/len(truth) if truth else None,
    'metrics_on_valid_outputs_only': {k: {'mae':sum(map(abs,v))/len(v),
       'rmse':math.sqrt(sum(t*t for t in v)/len(v))} for k,v in errors.items() if v}}, indent=2))
