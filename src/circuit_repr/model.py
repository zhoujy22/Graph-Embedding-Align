import torch
from torch import nn


class GraphEncoder(nn.Module):
    """Directed message passing; separate fan-in and fan-out channels."""
    def __init__(self, input_dim, hidden=128, layers=3):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden)
        self.layers = nn.ModuleList(nn.Linear(hidden * 3, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))

    def forward(self, x, edge_index):
        h = self.input(x).relu()
        src, dst = edge_index
        for layer, norm in zip(self.layers, self.norms):
            aggregates = []
            for a, b in ((src, dst), (dst, src)):
                agg = torch.zeros_like(h).index_add(0, b, h[a])
                degree = h.new_zeros(h.size(0)).index_add(0, b, h.new_ones(b.numel()))
                aggregates.append(agg / degree.clamp_min(1).unsqueeze(1))
            h = norm(h + layer(torch.cat([h] + aggregates, dim=-1)).relu())
        return h.mean(0)


class CircuitLM(nn.Module):
    def __init__(self, encoder, decoder, hidden=128, prefix_tokens=8):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.prefix_tokens = prefix_tokens
        dim = decoder.get_input_embeddings().weight.shape[1]
        self.projector = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(),
                                       nn.Linear(hidden * 2, dim * prefix_tokens))

    def prefix(self, x, edges):
        return self.projector(self.encoder(x, edges)).reshape(1, self.prefix_tokens, -1)

    def forward(self, x, edges, input_ids, labels):
        text = self.decoder.get_input_embeddings()(input_ids)
        embeds = torch.cat([self.prefix(x, edges).to(text.dtype), text], dim=1)
        masked = labels.new_full((1, self.prefix_tokens), -100)
        return self.decoder(inputs_embeds=embeds, attention_mask=torch.ones(embeds.shape[:2], device=embeds.device),
                            labels=torch.cat([masked, labels], dim=1))

    @torch.no_grad()
    def generate(self, x, edges, input_ids, **kwargs):
        text = self.decoder.get_input_embeddings()(input_ids)
        embeds = torch.cat([self.prefix(x, edges).to(text.dtype), text], dim=1)
        return self.decoder.generate(inputs_embeds=embeds,
            attention_mask=torch.ones(embeds.shape[:2], device=embeds.device), **kwargs)
