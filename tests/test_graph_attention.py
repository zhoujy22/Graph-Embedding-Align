import unittest
import torch
from circuit_repr.model import GraphEncoder, GraphTransformerLayer

class GraphAttentionTest(unittest.TestCase):
    def test_sparse_attention_matches_reference(self):
        torch.manual_seed(5)
        layer = GraphTransformerLayer(8, 2, 0.)
        h = torch.randn(4, 8, requires_grad=True)
        edges = torch.tensor([[0, 1, 0], [1, 2, 1]])
        src, dst, rel = GraphEncoder.message_edges(edges, 4)
        actual = layer.aggregate(h, src, dst, rel)
        q = layer.query(h).reshape(4, 2, 4)
        k = layer.key(h).reshape(4, 2, 4)
        v = layer.value(h).reshape(4, 2, 4)
        rk = layer.relation_key(rel).reshape(-1, 2, 4)
        rv = layer.relation_value(rel).reshape(-1, 2, 4)
        expected = []
        for node in range(4):
            mask = dst == node
            scores = (q[node] * (k[src[mask]] + rk[mask])).sum(-1) / 2
            expected.append((scores.softmax(0)[..., None] * (v[src[mask]] + rv[mask])).sum(0).flatten())
        torch.testing.assert_close(actual, torch.stack(expected))
        actual.square().sum().backward()
        for proj in [layer.query, layer.key, layer.value]:
            self.assertGreater(proj.weight.grad.abs().sum().item(), 0)

    def test_one_layer_locality_and_direction(self):
        torch.manual_seed(6)
        model = GraphEncoder(3, hidden=16, layers=1, heads=4, dropout=0.).eval()
        x = torch.randn(4, 3)
        edges = torch.tensor([[0, 1], [1, 2]])
        result = model.encode_nodes(x, edges)
        changed = x.clone(); changed[2] += torch.tensor([4., -3., 1.]); changed[3] *= 3
        torch.testing.assert_close(result[0], model.encode_nodes(changed, edges)[0])
        self.assertFalse(torch.allclose(result, model.encode_nodes(x, edges.flip(0))))
        replica = GraphEncoder(**model.config); replica.load_state_dict(model.state_dict()); replica.eval()
        torch.testing.assert_close(result, replica.encode_nodes(x, edges))
