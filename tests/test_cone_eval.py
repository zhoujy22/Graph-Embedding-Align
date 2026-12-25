import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from circuit_repr.group_model import FORMAT, GroupCircuitLM
from circuit_repr.model import GraphEncoder
from test_group_training import script, tiny

evaluation = script('evaluate_cones')


class ConeEvaluation(unittest.TestCase):
    def test_retrieval_and_collapse(self):
        samples = [(i//2,i//2,'r',i,{}) for i in range(8)]
        result = evaluation.evaluate(torch.eye(4).repeat_interleave(2,dim=0),samples)['macro']
        self.assertEqual(result['gap'],1)
        self.assertEqual(result['hit@1'],1)
        collapsed = evaluation.evaluate(torch.ones(8,4),samples)['macro']
        self.assertAlmostEqual(collapsed['gap'],0)
        self.assertAlmostEqual(collapsed['hit@1'],1/7)
        self.assertAlmostEqual(collapsed['hit@5'],5/7)

    def test_checkpoint_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, decoder = tiny()
            model = GroupCircuitLM(GraphEncoder(3,16,1,2,0),decoder)
            metadata = dict(graph_schema='test',vocabulary_sha256='test')
            ckpt = root/'model.pt'
            torch.save(dict(**metadata,group_format=FORMAT,encoder_config=model.encoder.config,
                            encoder=model.encoder.state_dict(),epoch=9,config=dict(stage='align',consistency_weight=.1),
                            heads={k:v for k,v in model.state_dict().items() if '_head.' in k}),ckpt)
            rows = []
            for i in range(2):
                members = []
                for j in range(3):
                    mid = f'{i}_{j}'
                    cone = dict(key=f'{i}_{min(j,1)}',endpoint='cell::r',endpoint_index=0,
                                attributes=[dict(type='$dff')],x=[[1.,float(i),float(min(j,1))]],edge_index=[[],[]])
                    (root/mid).write_text(json.dumps(dict(format='register_output_fanin_v1',cones=[cone, dict(cone, endpoint='cell::b',key=f'{i}_other',x=[[0.,1.,1.]])])))
                    members.append(dict(id=mid,cone_path=mid,task2='impl'))
                from circuit_repr.ranking import OBJECTIVES
                rows.append(dict(**metadata,id=str(i),design_group=str(i),split='validation',members=members,
                                 function='func',clock_period_ns=1.,target_ranks={k:[0,1,2] for k in OBJECTIVES},
                                 target_tiers={k:[[0],[1],[2]] for k in OBJECTIVES}))
            data = root/'groups.jsonl'
            data.write_text('\n'.join(map(json.dumps,rows)))
            out = root/'metrics.json'
            with patch('sys.argv',['eval','--within-design','--data',str(data),'--checkpoints',str(ckpt),'--output',str(out)]):
                evaluation.main()
            result = json.loads(out.read_text())
            self.assertEqual(result['unique_cone_versions'],4)
            self.assertEqual(result['results'][0]['within_design']['covered'],2)
            self.assertEqual(len(result['results'][0]['spaces']),4)
