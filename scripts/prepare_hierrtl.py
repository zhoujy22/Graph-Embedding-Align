"""Build a lightweight manifest; retain official splits and train-only scaling."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--root', default='data/extracted/ppa_slack')
p.add_argument('--output', default='data/processed/hierrtl.jsonl')
a = p.parse_args()
root = Path(a.root).resolve()
norm = json.loads((root / 'ppa_normalizer.json').read_text())
vocab = json.loads((root / 'vocabulary.json').read_text())
size = max(vocab.values()) + 1
counts = Counter()
out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
seen = set()
with out.open('w') as f:
    for line in (root / 'manifest.jsonl').open():
        r = json.loads(line)
        if r['rtl_sha256'] in seen: raise ValueError('Duplicate RTL hash')
        seen.add(r['rtl_sha256'])
        y = np.asarray(r['ppa'], dtype=np.float64)
        if not np.isfinite(y).all() or (y[:2] <= 0).any(): raise ValueError('Invalid PPA target')
        transformed = np.concatenate([np.log(y[:2]), np.sign(y[2:]) * np.log1p(np.abs(y[2:]))])
        target = (transformed - norm['mean']) / norm['std']
        row = dict(id=r['id'], design_group=r['rtl_sha256'], split={'valid':'validation'}.get(r['split'],r['split']),
            graph_path=str(root / r['graph']), vocabulary_size=size, input_dim=size+1,
            node_count=r['node_count'], targets=target.tolist(), raw_targets=r['ppa'], rtl_path=str(root / r['rtl']),
            source_map=str(root / r['source_map']), source=r['source'], top=r['top'])
        f.write(json.dumps(row)+'\n'); counts[row['split']] += 1
out.with_suffix('.normalizer.json').write_text(json.dumps(norm, indent=2)+'\n')
print(json.dumps(dict(counts), indent=2))
