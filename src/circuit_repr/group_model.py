"""Joint description generation and listwise ranking of an equivalence group."""
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from .cones import FrozenConeCache, load_cones, topology_prompt, register_endpoints
from .prompting import chat_tokens
from .ranking import OBJECTIVES, tier_ranks

FORMAT = 'equivalence_cones_v2'
FUNCTION_PROMPT = 'Describe the shared functionality of this equivalence group.'


def implementation_prompt(row):
    return ('Describe the implementation details of this circuit variant. '
            'Implementation conditions: Nangate45; clock period '
            f"{row['clock_period_ns']:g} ns. Area and power are minimized; setup slack is maximized.")


def read_groups(path, split=None):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    seen, members, families = set(), set(), {}
    schemas, vocabularies = set(), set()
    for r in rows:
        if r['id'] in seen: raise ValueError('Duplicate group')
        seen.add(r['id'])
        if r['split'] not in ('train', 'validation', 'test'): raise ValueError('Invalid split')
        if families.setdefault(r['design_group'], r['split']) != r['split']:
            raise ValueError('Family crosses splits')
        schemas.add(r['graph_schema']); vocabularies.add(r['vocabulary_sha256'])
        if len(r['members']) < 2 or not r['function'].strip(): raise ValueError('Invalid group')
        if not math.isfinite(r['clock_period_ns']) or r['clock_period_ns'] <= 0: raise ValueError('Invalid period')
        for m in r['members']:
            if m['id'] in members: raise ValueError('Variant appears in multiple groups')
            members.add(m['id'])
            if not m['task2'].strip(): raise ValueError('Missing implementation')
            if 'cone_path' in m:
                m['cone_path'] = str((Path(path).resolve().parent / m['cone_path']).resolve())
                if not Path(m['cone_path']).is_file(): raise ValueError('Missing cone artifact')
            if 'graph_path' in m:
                m['graph_path'] = str((Path(path).resolve().parent / m['graph_path']).resolve())
                if not Path(m['graph_path']).is_file(): raise ValueError('Missing graph')
        for objective in OBJECTIVES:
            ranks = tier_ranks(r['target_tiers'][objective], len(r['members']))
            if ranks != r['target_ranks'][objective]: raise ValueError('Ranks disagree with tiers')
    if len(schemas) > 1 or len(vocabularies) > 1: raise ValueError('Mixed graph schema or vocabulary')
    return [r for r in rows if split is None or r['split'] == split]


def listwise_loss(scores, ranks):
    """ListNet KL: equal ranks give equal mass; lower target rank is better."""
    target = torch.softmax(-ranks.float(), dim=0)
    return F.kl_div(F.log_softmax(scores.float(), dim=0), target, reduction='sum') / scores.shape[1]


def register_versions(functions, members):
    """One representative per register and cone key across all variants."""
    by_endpoint = {}
    expected = None
    for (vectors, data), member in zip(functions, members):
        endpoints = register_endpoints(member, data)
        if expected is None:
            expected = set(endpoints)
        if set(endpoints) != expected:
            raise ValueError(f"Register identities differ in {member['id']}. Check netlists or use --consistency-mode global")
        for name, i in endpoints.items():
            key = data['cones'][i]['key']
            by_endpoint.setdefault(name, {}).setdefault(key, vectors[i])
    return by_endpoint


def local_consistency(functions, members, by_endpoint=None):
    """Equal weight per changed register, then per distinct implementation pair."""
    if by_endpoint is None:
        by_endpoint = register_versions(functions, members)
    losses = []
    for versions in by_endpoint.values():
        if len(versions) < 2:
            continue
        z = F.normalize(torch.stack(list(versions.values())).float(), dim=-1)
        # Half squared distance of unit vectors equals 1 - cosine similarity.
        losses.append((z - z.mean(0)).square().sum() / (len(z) - 1))
    if not losses:
        return functions[0][0].float().sum() * 0, 0
    return torch.stack(losses).mean(), len(losses)


def within_design_contrast(by_endpoint, temperature):
    """Supervised contrastive loss over changed registers within one design."""
    # An unchanged register may repeat in every variant. Count its key only once.
    pool = {key: v for versions in by_endpoint.values() for key, v in versions.items()}
    losses, margins = [], []
    for versions in by_endpoint.values():
        if len(versions) < 2:
            continue
        negatives = [v for key, v in pool.items() if key not in versions]
        if not negatives:
            continue
        n = len(versions)
        with torch.autocast(device_type=negatives[0].device.type, enabled=False):
            z = F.normalize(torch.stack([*versions.values(), *negatives]).float(), dim=-1)
            sims = z[:n] @ z.T
            mask = torch.eye(n, dtype=torch.bool, device=z.device)
            pos = sims[:, :n][~mask].view(n, n - 1)
            neg = sims[:, n:]
            logits = torch.cat([pos, neg], dim=1) / temperature
            losses.append(-F.log_softmax(logits, dim=1)[:, :n-1].mean())
            margins.append((pos.detach().amax(1) - neg.detach().amax(1)).mean())
    if not losses:
        zero = next(iter(pool.values())).float().sum() * 0 if pool else None
        return zero, 0, zero
    return torch.stack(losses).mean(), len(losses), torch.stack(margins).mean()


class GroupCircuitLM(nn.Module):
    def __init__(self, encoder, decoder, prefix_tokens=1, connectivity_only=False, checkpoint_tasks=False, consistency_mode='local'):
        super().__init__()
        self.encoder, self.decoder, self.prefix_tokens = encoder, decoder, prefix_tokens
        h = encoder.config['hidden']; d = decoder.get_input_embeddings().weight.shape[1]
        self.function_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.implementation_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.projector = nn.Sequential(nn.Linear(h, h * 2), nn.GELU(), nn.Linear(h * 2, d * prefix_tokens))
        self.ranking_head = nn.Linear(d, len(OBJECTIVES))
        encoder.requires_grad_(False)
        self.cone_cache = FrozenConeCache()
        self.connectivity_only = connectivity_only
        self.checkpoint_tasks = checkpoint_tasks
        self.consistency_mode = consistency_mode

    def representations(self, row, device, compute_consistency=True):
        functions, implementations, summaries = [], [], []
        for member in row['members']:
            data = load_cones(member)
            g = torch.stack([self.cone_cache.encode(c, self.encoder, device) for c in data['cones']])
            f = self.function_head(g)
            functions.append((f, data))
            implementations.append((f + self.implementation_head(g), data))
            if self.consistency_mode == 'global':
                summaries.append(F.normalize(f.float().mean(0), dim=-1))
        self.changed_registers = 0
        if not compute_consistency:
            consistency = None
        elif self.consistency_mode == 'global':
            summaries = torch.stack(summaries)
            consistency = (summaries - summaries.mean(0)).square().mean()
        else:
            consistency, self.changed_registers = local_consistency(functions, row['members'])
        return functions, implementations, consistency

    def assemble(self, vector, tokenizer, prompt, device, answer=None, max_length=1024):
        vectors, data = vector
        count = len(vectors)
        prompt = topology_prompt(data, self.connectivity_only) + '\nTask: ' + prompt
        ids, labels, pos = chat_tokens(tokenizer, prompt, device, answer, max_length, count)
        text = self.decoder.get_input_embeddings()(ids)
        prefix = self.projector(vectors).reshape(1, count, -1).to(text.dtype)
        embeds = torch.cat([text[:, :pos], prefix, text[:, pos:]], dim=1)
        # The last prompt token precedes every answer token, so ranking cannot read gold text.
        prompt_end = ids.shape[1] if labels is None else int((labels[0] == -100).sum())
        if labels is not None:
            labels = torch.cat([labels[:, :pos], labels.new_full((1, count), -100), labels[:, pos:]], dim=1)
        return dict(inputs_embeds=embeds, attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long, device=device),
                    labels=labels), prompt_end + count - 1

    def _answer_loss(self, inputs_embeds, attention_mask, labels, index):
        # chat_tokens always places the full, unpadded assistant target at the end.
        hidden = self.decoder.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                         use_cache=False, return_dict=True).last_hidden_state[0]
        targets = labels[0, index + 1:]
        def chunk_loss(states, ids):
            logits = self.decoder.get_output_embeddings()(states)
            return F.cross_entropy(logits.float(), ids, reduction='sum')
        parts = []
        for start in range(0, len(targets), 128):
            ids = targets[start:start + 128]
            states = hidden[index + start:index + start + len(ids)]
            if torch.is_grad_enabled():
                parts.append(checkpoint(chunk_loss, states, ids, use_reentrant=False))
            else:
                parts.append(chunk_loss(states, ids))
        return torch.stack(parts).sum() / len(targets), hidden[index].clone()

    def task_loss(self, args, index):
        # Recompute one variant/task at a time, including when frozen Qwen is in eval mode.
        if self.checkpoint_tasks and torch.is_grad_enabled():
            return checkpoint(self._answer_loss, **args, index=index, use_reentrant=False)
        return self._answer_loss(**args, index=index)

    def forward(self, row, tokenizer, device, max_length=1024, consistency_weight=.1, rank_weight=1.,
                contrastive_weight=0., temperature=.07):
        shared, variants, consistency = self.representations(row, device, compute_consistency=not contrastive_weight)
        contrastive = margin = shared[0][0].new_zeros((), dtype=torch.float32)
        eligible = 0
        if contrastive_weight:
            if self.consistency_mode != 'local':
                raise ValueError('Within-design contrast requires local consistency')
            endpoints = register_versions(shared, row['members'])
            consistency, self.changed_registers = local_consistency(shared, row['members'], endpoints)
            if endpoints:
                contrastive, eligible, margin = within_design_contrast(endpoints, temperature)
        function_losses = []
        for vector in shared:
            args, index = self.assemble(vector, tokenizer, FUNCTION_PROMPT, device, row['function'], max_length)
            function_losses.append(self.task_loss(args, index)[0])
        function_loss = torch.stack(function_losses).mean()
        losses, scores = [], []
        for variant_index, (vector, member) in enumerate(zip(variants, row['members'])):
            args, index = self.assemble(vector, tokenizer, implementation_prompt(row), device, member['task2'], max_length)
            answer_loss, prompt_state = self.task_loss(args, index)
            losses.append(answer_loss)
            scores.append(self.ranking_head(prompt_state))
        scores = torch.stack(scores)
        targets = scores.new_tensor([row['target_ranks'][k] for k in OBJECTIVES]).t()
        ranking_loss = listwise_loss(scores, targets)
        implementation_loss = torch.stack(losses).mean()
        loss = function_loss + implementation_loss + consistency_weight * consistency + rank_weight * ranking_loss
        loss = loss + contrastive_weight * contrastive
        return dict(loss=loss, contrastive_loss=contrastive, contrastive_registers=loss.new_tensor(eligible),
                    contrastive_coverage=loss.new_tensor(float(eligible > 0)), within_design_margin=margin,
                    function_loss=function_loss, implementation_loss=implementation_loss,
                    consistency_loss=consistency, ranking_loss=ranking_loss,
                    changed_registers=loss.new_tensor(self.changed_registers))

    @torch.no_grad()
    def predict(self, row, tokenizer, device, max_length=1024, max_new_tokens=256):
        shared, variants, _ = self.representations(row, device, compute_consistency=False)
        def generate(vector, prompt):
            args, _ = self.assemble(vector, tokenizer, prompt, device, max_length=max_length)
            args.pop('labels')
            ids = self.decoder.generate(**args, max_new_tokens=max_new_tokens, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
            return tokenizer.decode(ids[0], skip_special_tokens=True)
        functions = [generate(vector, FUNCTION_PROMPT) for vector in shared]
        descriptions, scores = [], []
        for variant_index, (vector, member) in enumerate(zip(variants, row['members'])):
            args, index = self.assemble(vector, tokenizer, implementation_prompt(row), device, max_length=max_length)
            args.pop('labels')
            state = self.decoder.base_model(**args, use_cache=False, return_dict=True).last_hidden_state[0, index]
            scores.append(self.ranking_head(state).float())
            del state
            descriptions.append(dict(id=member['id'], function=functions[variant_index],
                                     implementation=generate(vector, implementation_prompt(row))))
        return descriptions, torch.stack(scores).cpu()
