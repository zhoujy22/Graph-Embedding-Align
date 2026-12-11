"""Graph-only self-supervision. No PPA or text labels are read here."""
import torch
from torch import nn
from torch.nn import functional as F


def corrupt_graph(x, edges, vocabulary_size, mask_ratio, edge_ratio, generator):
    n = len(x)
    masked = torch.randperm(n, generator=generator)[:max(1, round(n * mask_ratio))]
    features = x.clone()
    # Hide every feature, including the register flag which can reveal node type.
    features[masked.to(x.device)] = 0
    pairs = sorted(set(map(tuple, edges.detach().cpu().t().tolist())))
    order = torch.randperm(len(pairs), generator=generator).tolist()
    count = max(1, round(len(pairs) * edge_ratio)) if pairs else 0
    positives = [pairs[i] for i in order[:count]]
    # Remove duplicates together, so held-out edges never remain visible.
    removed = set(positives)
    kept = [p for p in pairs if p not in removed]
    existing = set(pairs)
    negatives = set()
    # Bounded rejection sampling avoids materializing N x N for large circuits.
    for _ in range(20):
        if len(negatives) >= len(positives): break
        candidates = torch.randint(n, (max(16, 4 * len(positives)), 2), generator=generator).tolist()
        for a, b in candidates:
            if a != b and (a, b) not in existing: negatives.add((a, b))
            if len(negatives) >= len(positives): break
    def tensor(ps):
        return torch.tensor(ps, dtype=torch.long, device=x.device).reshape(-1, 2).t().contiguous()
    return features, tensor(kept), masked.to(x.device), tensor(positives), tensor(sorted(negatives))


class GraphPretrainer(nn.Module):
    def __init__(self, encoder, hidden, vocabulary_size, mask_ratio=.15, edge_ratio=.15, edge_weight=1.):
        super().__init__()
        if not 0 < mask_ratio <= 1 or not 0 < edge_ratio <= 1 or edge_weight < 0:
            raise ValueError('Mask/drop ratios must be in (0, 1]; edge weight must be nonnegative')
        self.encoder = encoder
        self.node_head = nn.Linear(hidden, vocabulary_size)
        self.edge_head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.vocabulary_size = vocabulary_size
        self.mask_ratio, self.edge_ratio, self.edge_weight = mask_ratio, edge_ratio, edge_weight

    def forward(self, x, edges, generator):
        v = self.vocabulary_size
        if x.shape[1] != v + 1 or not torch.all((x[:, :v] == 0) | (x[:, :v] == 1)) or not torch.all(x[:, :v].sum(1) == 1):
            raise ValueError('SSL requires node-type one-hot features plus register flag')
        corrupted, visible, masked, pos, neg = corrupt_graph(x, edges, v, self.mask_ratio, self.edge_ratio, generator)
        h = self.encoder.encode_nodes(corrupted, visible)
        node_loss = F.cross_entropy(self.node_head(h[masked]), x[masked, :v].argmax(-1))
        edge_loss = h.sum() * 0
        if pos.shape[1] and neg.shape[1]:
            def score(e): return self.edge_head(torch.cat([h[e[0]], h[e[1]]], -1)).squeeze(-1)
            # Equal weight for the two classes even in dense graphs with few negatives.
            edge_loss = (F.binary_cross_entropy_with_logits(score(pos), h.new_ones(pos.shape[1])) +
                         F.binary_cross_entropy_with_logits(score(neg), h.new_zeros(neg.shape[1]))) / 2
        return {'loss': node_loss + self.edge_weight * edge_loss,
                'node_loss': node_loss, 'edge_loss': edge_loss}
