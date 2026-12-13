import json
import unittest
import torch
from circuit_repr.model import GraphEncoder
from circuit_repr.pretrain import GraphPretrainer, corrupt_graph
from circuit_repr.data import answer_for, tokens

class PretrainTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.cat([torch.eye(3), torch.ones(3, 1)], 1)
        self.edges = torch.tensor([[0, 0, 1], [1, 1, 2]])

    def test_corruption_no_leakage(self):
        x, visible, masked, pos, neg = corrupt_graph(self.x, self.edges, 3, .5, .5, torch.Generator().manual_seed(4))
        self.assertEqual(x[masked].abs().sum().item(), 0)
        pairs = lambda e: set(map(tuple, e.t().tolist()))
        self.assertFalse(pairs(pos) & pairs(visible))
        self.assertFalse(pairs(neg) & pairs(self.edges))
        self.assertEqual(pairs(pos) | pairs(visible), pairs(self.edges))

    def test_ssl_gradients_and_empty_edges(self):
        model = GraphPretrainer(GraphEncoder(4, 16, heads=4, dropout=0.), 16, 3)
        for edges in [self.edges, torch.empty(2, 0, dtype=torch.long)]:
            model.zero_grad()
            result = model(self.x, edges, torch.Generator().manual_seed(9))
            self.assertTrue(torch.isfinite(result['loss']))
            result['loss'].backward()
            self.assertGreater(sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None), 0)
            for layer in model.encoder.layers:
                self.assertGreater(layer.value.weight.grad.abs().sum().item(), 0)
            if edges.numel():
                self.assertGreater(model.edge_head[0].weight.grad.abs().sum().item(), 0)
        self.assertEqual(result['edge_loss'].item(), 0)

    def test_task3_labels_not_in_prompt(self):
        row = {'id': 'a', 'raw_targets': [12.34, .56, -.78, -9.1]}
        self.assertEqual(json.loads(answer_for(row, 'task3'))['area_um2'], 12.34)
        class Tokenizer:
            eos_token_id = 1
            chat_template = 'test'
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                text = ''.join(m['role'] + ':\n' + m['content'] + '<end>\n' for m in messages)
                return text + ('assistant:\n' if add_generation_prompt else '')
            def encode(self, text, **kwargs): return [ord(c) + 2 for c in text]
        ids, labels, _ = tokens(row, 'task3', Tokenizer(), 'cpu')
        prompt = ''.join(chr(int(t)-2) for t in ids[labels == -100])
        self.assertNotIn('12.34', prompt)
        self.assertGreater((labels != -100).sum().item(), 0)
        with self.assertRaises(ValueError): answer_for({'id':'b','raw_targets':[1,2,float('nan'),4]}, 'task3')
