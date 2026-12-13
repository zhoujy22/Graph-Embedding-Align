"""Single-graph steps keep variable-size graphs simple and memory predictable."""
import argparse
import json
import random
from pathlib import Path
import torch
from .data import read_records, graph, tokens, answer_for
from .pretrain import GraphPretrainer
from .prompting import PROMPT_FORMAT
from .model import GraphEncoder, CircuitLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--stage', choices=['pretrain', 'align', 'lora'], required=True)
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--task', choices=['task1', 'task2', 'task3'], default='task1')
    p.add_argument('--checkpoint')
    p.add_argument('--output', default='outputs/run')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--hidden', type=int, default=768)
    p.add_argument('--gnn-layers', type=int, default=4)
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--device', default='cpu')
    p.add_argument('--mask-ratio', type=float, default=.15)
    p.add_argument('--edge-ratio', type=float, default=.15)
    p.add_argument('--edge-weight', type=float, default=1.)
    p.add_argument('--max-length', type=int, default=1024)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.epochs < 1: raise ValueError('epochs must be positive')
    random.seed(args.seed); torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    rows = read_records(args.data, 'train')
    valid = read_records(args.data, 'validation')
    if not rows:
        raise ValueError('No training graphs')
    encoder = GraphEncoder(graph(rows[0], 'cpu')[0].shape[1], args.hidden,
                           args.gnn_layers, args.heads, args.dropout)
    if args.stage == 'pretrain':
        vocab = rows[0].get('vocabulary_size')
        if not vocab: raise ValueError('SSL requires vocabulary_size in the data manifest')
        model = GraphPretrainer(encoder, args.hidden, vocab, args.mask_ratio, args.edge_ratio, args.edge_weight)
    else:
        for row in rows + valid: answer_for(row, args.task)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        decoder = AutoModelForCausalLM.from_pretrained(args.model)
        decoder.requires_grad_(False)
        if args.stage == 'lora':
            from peft import get_peft_model, LoraConfig
            decoder = get_peft_model(decoder, LoraConfig(r=8, lora_alpha=16,
                target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        model = CircuitLM(encoder, decoder, args.hidden)
        encoder.requires_grad_(False)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if state.get('pretraining_objective') != 'masked_nodes_directed_edges':
            raise ValueError('Use a new graph-self-supervised checkpoint, not an old PPA checkpoint')
        if state.get('encoder_config') != encoder.config:
            raise ValueError('Encoder architecture differs from checkpoint; match encoder flags or retrain')
        encoder.load_state_dict(state['encoder'])
        if args.stage == 'lora' and 'projector' not in state:
            raise ValueError('LoRA requires a trained alignment projector checkpoint')
        if args.stage != 'pretrain' and 'projector' in state:
            if state.get('prompt_format') != PROMPT_FORMAT:
                raise ValueError('Old prompt format: restart alignment from the SSL encoder checkpoint')
            model.projector.load_state_dict(state['projector'])
    elif args.stage != 'pretrain':
        raise ValueError('Alignment requires --checkpoint from pretraining; LoRA should use alignment checkpoint')
    model.to(args.device)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=args.lr)
    def loss_for(row, rng):
        x, edges = graph(row, args.device)
        if args.stage == 'pretrain':
            return model(x, edges, rng)['loss']
        ids, labels, position = tokens(row, args.task, tokenizer, args.device, args.max_length, model.prefix_tokens)
        return model(x, edges, ids, labels, position).loss
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        if args.stage != 'pretrain':
            encoder.eval()  # Frozen encoder must not inject dropout noise.
            if args.stage == 'align': model.decoder.eval()
        random.shuffle(rows); total = 0
        for row in rows:
            optimizer.zero_grad(); loss = loss_for(row, generator)
            if not torch.isfinite(loss): raise ValueError('Non-finite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); total += loss.item()
        model.eval()
        with torch.no_grad():
            validation_rng = torch.Generator().manual_seed(args.seed + 1)
            val = sum(loss_for(r, validation_rng).item() for r in valid) / len(valid) if valid else None
        print(json.dumps({'epoch': epoch, 'train_loss': total / len(rows), 'validation_loss': val}), flush=True)
    state = {'encoder': encoder.state_dict(), 'config': vars(args), 'input_dim': graph(rows[0], 'cpu')[0].shape[1]}
    state['encoder_config'] = encoder.config
    state['pretraining_objective'] = 'masked_nodes_directed_edges'
    if args.stage == 'pretrain':
        state['node_head'] = model.node_head.state_dict()
        state['edge_head'] = model.edge_head.state_dict()
    else:
        state['prompt_format'] = PROMPT_FORMAT
        state['projector'] = model.projector.state_dict()
        tokenizer.save_pretrained(out / 'tokenizer')
        if args.stage == 'lora': model.decoder.save_pretrained(out / 'adapter')
    torch.save(state, out / 'model.pt')

if __name__ == '__main__': main()
