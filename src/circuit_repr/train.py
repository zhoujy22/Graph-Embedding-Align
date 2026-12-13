"""Single-graph steps keep variable-size graphs simple and memory predictable."""
import argparse
import json
import random
import os
from contextlib import nullcontext
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from pathlib import Path
import torch
from .data import read_records, graph, tokens, answer_for
from .pretrain import GraphPretrainer
from .prompting import PROMPT_FORMAT
from .model import GraphEncoder, CircuitLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--stage', choices=['pretrain', 'align', 'finetune'], required=True)
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--task', choices=['task1', 'task2', 'task3'], default='task1')
    p.add_argument('--checkpoint')
    p.add_argument('--output', default='outputs/run')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=None)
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
    p.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    p.add_argument('--grad-accum-steps', type=int, default=1)
    p.add_argument('--gradient-checkpointing', action='store_true')
    args = p.parse_args()
    if args.lr is None: args.lr = 2e-5 if args.stage == 'finetune' else 1e-4
    if args.grad_accum_steps < 1: raise ValueError('grad-accum-steps must be positive')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    if world > 1:
        if args.device.startswith('cuda'):
            local_rank = int(os.environ['LOCAL_RANK'])
            torch.cuda.set_device(local_rank)
            args.device = f'cuda:{local_rank}'
        dist.init_process_group(backend='nccl' if args.device.startswith('cuda') else 'gloo')
    if args.precision == 'bf16' and not args.device.startswith('cuda'):
        raise ValueError('bf16 training requires CUDA; use fp32 for CPU')
    if args.epochs < 1: raise ValueError('epochs must be positive')
    random.seed(args.seed); torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + rank)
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
        decoder.requires_grad_(args.stage == 'finetune')
        decoder.config.use_cache = False
        if args.gradient_checkpointing:
            decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model = CircuitLM(encoder, decoder, args.hidden)
        encoder.requires_grad_(False)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if state.get('pretraining_objective') != 'masked_nodes_directed_edges':
            raise ValueError('Use a new graph-self-supervised checkpoint, not an old PPA checkpoint')
        if state.get('encoder_config') != encoder.config:
            raise ValueError('Encoder architecture differs from checkpoint; match encoder flags or retrain')
        encoder.load_state_dict(state['encoder'])
        if args.stage != 'pretrain' and 'projector' in state:
            if state['config']['stage'] != 'align':
                raise ValueError('Use an align checkpoint for stage initialization (not a fine-tuned checkpoint)')
            if state['config']['model'] != args.model or state['config']['task'] != args.task:
                raise ValueError('Alignment checkpoint must match --model and --task')
        if args.stage == 'finetune' and 'projector' not in state:
            raise ValueError('Full fine-tuning requires a trained alignment projector checkpoint')
        if args.stage != 'pretrain' and 'projector' in state:
            if state.get('prompt_format') != PROMPT_FORMAT:
                raise ValueError('Old prompt format: restart alignment from the SSL encoder checkpoint')
            model.projector.load_state_dict(state['projector'])
    elif args.stage != 'pretrain':
        raise ValueError('Alignment requires --checkpoint from pretraining; fine-tuning should use alignment checkpoint')
    model.to(args.device)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=args.lr)
    wrapped = DDP(model, device_ids=[torch.cuda.current_device()] if args.device.startswith('cuda') else None,
                  find_unused_parameters=args.stage == 'pretrain') if world > 1 else model
    sampler = DistributedSampler(rows, num_replicas=world, rank=rank, seed=args.seed, shuffle=True)
    def loss_for(row, rng, training=False):
        x, edges = graph(row, args.device)
        runner = wrapped if training else model
        with torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16,
                            enabled=args.precision == 'bf16'):
            if args.stage == 'pretrain':
                return runner(x, edges, rng)['loss']
            ids, labels, position = tokens(row, args.task, tokenizer, args.device, args.max_length, model.prefix_tokens)
            return runner(x, edges, ids, labels, position).loss
    out = Path(args.output)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        print(json.dumps({'stage': args.stage, 'world_size': world, 'precision': args.precision,
                          'effective_batch_size': world * args.grad_accum_steps,
                          'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}), flush=True)
    for epoch in range(args.epochs):
        model.train()
        if args.stage != 'pretrain':
            encoder.eval()
            if args.stage == 'align': model.decoder.eval()
        sampler.set_epoch(epoch)
        indices = list(sampler)
        total = 0.
        optimizer.zero_grad(set_to_none=True)
        for step, index in enumerate(indices):
            group_start = (step // args.grad_accum_steps) * args.grad_accum_steps
            group_size = min(args.grad_accum_steps, len(indices) - group_start)
            update = (step + 1) % args.grad_accum_steps == 0 or step + 1 == len(indices)
            sync = wrapped.no_sync() if world > 1 and not update else nullcontext()
            with sync:
                loss = loss_for(rows[index], generator, training=True)
                if not torch.isfinite(loss): raise ValueError('Non-finite loss')
                (loss / group_size).backward()
            if update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total += loss.item()
        model.eval()
        val_total = 0.
        # Unpadded validation shards: every example counted exactly once.
        with torch.no_grad():
            for index in range(rank, len(valid), world):
                validation_rng = torch.Generator().manual_seed(args.seed + 1 + index)
                val_total += loss_for(valid[index], validation_rng).item()
        stats = torch.tensor([total, len(indices), val_total, len(valid[rank::world])],
                             dtype=torch.float64, device=args.device)
        if world > 1: dist.all_reduce(stats)
        if rank == 0:
            print(json.dumps({'epoch': epoch, 'train_loss': (stats[0] / stats[1]).item(),
                              'validation_loss': (stats[2] / stats[3]).item() if stats[3] else None}), flush=True)
    if world > 1: dist.barrier()
    if rank != 0:
        dist.destroy_process_group()
        return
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
        if args.stage == 'finetune':
            model.decoder.config.use_cache = True
            model.decoder.save_pretrained(out / 'llm', safe_serialization=True)
    torch.save(state, out / 'model.pt')
    if world > 1: dist.destroy_process_group()

if __name__ == '__main__': main()
