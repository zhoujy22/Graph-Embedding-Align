"""Single-graph steps keep variable-size graphs simple and memory predictable."""
import argparse
import json
import random
from pathlib import Path
import torch
from .data import read_records, graph, tokens
from .model import GraphEncoder, CircuitLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--stage', choices=['pretrain', 'align', 'lora'], required=True)
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--task', choices=['task1', 'task2'], default='task1')
    p.add_argument('--checkpoint')
    p.add_argument('--output', default='outputs/run')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    random.seed(42); torch.manual_seed(42)
    rows = read_records(args.data, 'train')
    valid = read_records(args.data, 'validation')
    if not rows:
        raise ValueError('No training graphs')
    encoder = GraphEncoder(graph(rows[0], 'cpu')[0].shape[1], args.hidden)
    if args.stage == 'pretrain':
        model = torch.nn.ModuleDict({'encoder': encoder, 'head': torch.nn.Linear(args.hidden, len(rows[0]['targets']))})
    else:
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
        encoder.load_state_dict(state['encoder'])
        if args.stage == 'lora' and 'projector' not in state:
            raise ValueError('LoRA requires a trained alignment projector checkpoint')
        if args.stage != 'pretrain' and 'projector' in state:
            model.projector.load_state_dict(state['projector'])
    elif args.stage != 'pretrain':
        raise ValueError('Alignment requires --checkpoint from pretraining; LoRA should use alignment checkpoint')
    model.to(args.device)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=args.lr)
    def loss_for(row):
        x, edges = graph(row, args.device)
        if args.stage == 'pretrain':
            target = torch.tensor(row['targets'], dtype=torch.float32, device=args.device)
            return torch.nn.functional.mse_loss(model['head'](encoder(x, edges)), target)
        ids, labels = tokens(row, args.task, tokenizer, args.device)
        return model(x, edges, ids, labels).loss
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train(); random.shuffle(rows); total = 0
        for row in rows:
            optimizer.zero_grad(); loss = loss_for(row)
            if not torch.isfinite(loss): raise ValueError('Non-finite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); total += loss.item()
        model.eval()
        with torch.no_grad():
            val = sum(loss_for(r).item() for r in valid) / len(valid) if valid else None
        print(json.dumps({'epoch': epoch, 'train_loss': total / len(rows), 'validation_loss': val}), flush=True)
    state = {'encoder': encoder.state_dict(), 'config': vars(args), 'input_dim': graph(rows[0], 'cpu')[0].shape[1]}
    if args.stage == 'pretrain': state['head'] = model['head'].state_dict()
    else:
        state['projector'] = model.projector.state_dict()
        tokenizer.save_pretrained(out / 'tokenizer')
        if args.stage == 'lora': model.decoder.save_pretrained(out / 'adapter')
    torch.save(state, out / 'model.pt')

if __name__ == '__main__': main()
