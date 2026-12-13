import math
import torch
from torch import nn


class GraphTransformerLayer(nn.Module):
    """Sparse neighbor attention with self/incoming/outgoing relation embeddings."""
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.query, self.key, self.value = (nn.Linear(hidden, hidden) for _ in range(3))
        # 0: self, 1: original source -> destination, 2: reverse traversal.
        self.relation_key = nn.Embedding(3, hidden)
        self.relation_value = nn.Embedding(3, hidden)
        self.output = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden * 4), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden * 4, hidden))

    def aggregate(self, h, sender, receiver, relation):
        n = len(h)
        q = self.query(h).reshape(n, self.heads, self.head_dim)
        k = self.key(h).reshape(n, self.heads, self.head_dim)
        v = self.value(h).reshape(n, self.heads, self.head_dim)
        rk = self.relation_key(relation).reshape(-1, self.heads, self.head_dim)
        rv = self.relation_value(relation).reshape(-1, self.heads, self.head_dim)
        scores = (q[receiver] * (k[sender] + rk)).sum(-1) / math.sqrt(self.head_dim)
        index = receiver[:, None].expand(-1, self.heads)
        maximum = scores.new_full((n, self.heads), -torch.inf)
        maximum.scatter_reduce_(0, index, scores.detach(), reduce='amax', include_self=True)
        weights = (scores - maximum[receiver]).exp()
        denom = weights.new_zeros(n, self.heads).index_add(0, receiver, weights)
        weights = self.dropout(weights / denom[receiver].clamp_min(torch.finfo(weights.dtype).tiny))
        messages = weights[..., None] * (v[sender] + rv)
        return messages.new_zeros(n, self.heads, self.head_dim).index_add(0, receiver, messages).reshape(n, -1)

    def forward(self, h, sender, receiver, relation):
        h = h + self.dropout(self.output(self.aggregate(self.norm1(h), sender, receiver, relation)))
        return h + self.dropout(self.ffn(self.norm2(h)))


class GraphEncoder(nn.Module):
    """Four message-passing layers whose aggregator is sparse Transformer attention."""
    def __init__(self, input_dim, hidden=768, layers=4, heads=12, dropout=0.1,
                 architecture='neighbor_transformer_v1'):
        super().__init__()
        if heads < 1 or hidden < 1 or hidden % heads or layers < 1:
            raise ValueError('Positive hidden/layers/heads required; hidden must be divisible by heads')
        if architecture != 'neighbor_transformer_v1': raise ValueError('Unsupported encoder architecture')
        self.config = dict(input_dim=input_dim, hidden=hidden, layers=layers,
                           heads=heads, dropout=dropout, architecture=architecture)
        self.input = nn.Linear(input_dim, hidden)
        self.layers = nn.ModuleList(GraphTransformerLayer(hidden, heads, dropout) for _ in range(layers))
        self.output_norm = nn.LayerNorm(hidden)

    @staticmethod
    def message_edges(edge_index, n):
        # Deduplicate same-direction edges. A self-loop is represented exactly once.
        edges = torch.unique(edge_index.t(), dim=0).t()
        src, dst = edges[:, edges[0] != edges[1]]
        nodes = torch.arange(n, device=edge_index.device)
        sender = torch.cat([nodes, src, dst])
        receiver = torch.cat([nodes, dst, src])
        relation = torch.cat([torch.zeros_like(nodes), torch.ones_like(src), torch.full_like(src, 2)])
        return sender, receiver, relation

    def encode_nodes(self, x, edge_index):
        if len(x) == 0: raise ValueError('Empty graph')
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError('edge_index must have shape [2, E]')
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= len(x)):
            raise ValueError('Invalid edge endpoint')
        sender, receiver, relation = self.message_edges(edge_index, len(x))
        h = self.input(x)
        for layer in self.layers:
            h = layer(h, sender, receiver, relation)
        return self.output_norm(h)

    def forward(self, x, edge_index):
        return self.encode_nodes(x, edge_index).mean(0)


class CircuitLM(nn.Module):
    def __init__(self, encoder, decoder, hidden=768, prefix_tokens=8):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.prefix_tokens = prefix_tokens
        dim = decoder.get_input_embeddings().weight.shape[1]
        self.projector = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(),
                                       nn.Linear(hidden * 2, dim * prefix_tokens))

    def prefix(self, x, edges):
        return self.projector(self.encoder(x, edges)).reshape(1, self.prefix_tokens, -1)

    def assemble(self, x, edges, input_ids, circuit_position, labels=None):
        if input_ids.shape[0] != 1 or not 0 <= circuit_position <= input_ids.shape[1]:
            raise ValueError('Expected one graph with a valid circuit insertion position')
        text = self.decoder.get_input_embeddings()(input_ids)
        graph = self.prefix(x, edges).to(text.dtype)
        embeds = torch.cat([text[:, :circuit_position], graph, text[:, circuit_position:]], dim=1)
        attention_mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        if labels is not None:
            if labels.shape != input_ids.shape: raise ValueError('Label/input shape mismatch')
            masked = labels.new_full((1, self.prefix_tokens), -100)
            labels = torch.cat([labels[:, :circuit_position], masked, labels[:, circuit_position:]], dim=1)
        return embeds, attention_mask, labels

    def forward(self, x, edges, input_ids, labels, circuit_position):
        embeds, attention_mask, labels = self.assemble(x, edges, input_ids, circuit_position, labels)
        return self.decoder(inputs_embeds=embeds, attention_mask=attention_mask, labels=labels)

    @torch.no_grad()
    def generate(self, x, edges, input_ids, circuit_position, **kwargs):
        embeds, attention_mask, _ = self.assemble(x, edges, input_ids, circuit_position)
        return self.decoder.generate(inputs_embeds=embeds, attention_mask=attention_mask, **kwargs)
