import unittest
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from circuit_repr.model import GraphEncoder, CircuitLM

class ModelTest(unittest.TestCase):
    def test_permutation_and_gradient(self):
        torch.manual_seed(7)
        encoder = GraphEncoder(3, 16, heads=4, dropout=0.)
        x = torch.eye(3); edges = torch.tensor([[0, 1], [1, 2]])
        permutation = torch.tensor([2, 0, 1]); inverse = permutation.argsort()
        torch.testing.assert_close(encoder(x, edges), encoder(x[permutation], inverse[edges]))
        decoder = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=1, n_head=2))
        decoder.requires_grad_(False)
        model = CircuitLM(encoder, decoder, 16, 2)
        ids = torch.tensor([[1, 2, 3, 4]])
        labels = torch.tensor([[-100, -100, 3, 4]])
        loss = model(x, edges, ids, labels, 1).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(model.projector[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(encoder.input.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in decoder.parameters()))

if __name__ == '__main__': unittest.main()
