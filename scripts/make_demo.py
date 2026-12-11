"""Synthetic plumbing data only; NEVER report these as benchmark results."""
import json
from pathlib import Path
p = Path('data/processed/demo.jsonl'); p.parent.mkdir(parents=True, exist_ok=True)
with p.open('w') as f:
    for i in range(30):
        f.write(json.dumps({'id': f'demo-{i}', 'design_group': f'demo-{i}',
          'x': [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]], 'edge_index': [[0,1],[1,2]],
          'targets': [0.1,0.2], 'task1': 'Synthetic pipeline example.',
          'task2': 'Three synthetic nodes connected in a chain.'}) + '\n')
print(p)
