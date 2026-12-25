"""Group-level alignment / full fine-tuning. Each DDP sample is a complete group."""
import argparse
import math
import json
import os
from pathlib import Path
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from .model import GraphEncoder
from .group_model import FORMAT, GroupCircuitLM, read_groups
from .data import graph


def build_optimizer(model, stage, lr, alignment_lr=None, ranking_lr=None):
    """Group the unwrapped model's unique trainable parameters by role."""
    rates = {'alignment': lr}
    if stage == 'finetune':
        rates = dict(decoder=lr, alignment=2 * lr if alignment_lr is None else alignment_lr,
                     ranking=10 * lr if ranking_lr is None else ranking_lr)
    groups = {name: dict(name=name, params=[], lr=rate) for name, rate in rates.items()}
    roles = dict(decoder='decoder', function_head='alignment', implementation_head='alignment',
                 projector='alignment', ranking_head='ranking')
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        role = roles.get(name.split('.', 1)[0])
        if role is None or (stage == 'align' and role == 'decoder'):
            raise ValueError(f'Unexpected trainable parameter: {name}')
        groups['alignment' if stage == 'align' else role]['params'].append(param)
    if any(not group['params'] for group in groups.values()):
        raise ValueError('Missing trainable parameters in an optimizer group')
    return torch.optim.AdamW(list(groups.values()), lr=lr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True); p.add_argument('--checkpoint', required=True)
    p.add_argument('--stage', choices=['align', 'finetune'], required=True)
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--output', required=True); p.add_argument('--device', default='cpu')
    p.add_argument('--epochs', type=int, default=2); p.add_argument('--lr', type=float)
    p.add_argument('--alignment-lr', type=float, help='Finetune function/implementation heads and projector (default 2x --lr)')
    p.add_argument('--ranking-lr', type=float, help='Finetune ranking head (default 10x --lr)')
    p.add_argument('--max-length', type=int, default=16384); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--precision', choices=['fp32','bf16'], default='fp32')
    p.add_argument('--grad-accum-steps', type=int, default=1)
    p.add_argument('--gradient-checkpointing', action='store_true')
    p.add_argument('--consistency-mode', choices=['local','global'], help='Default: local for alignment, inherit for fine-tuning')
    p.add_argument('--consistency-weight', type=float, default=.1); p.add_argument('--rank-weight', type=float, default=1.)
    p.add_argument('--contrastive-weight', type=float, default=0., help='Within-design register contrast, disabled by default')
    p.add_argument('--temperature', type=float, default=.07)
    p.add_argument('--connectivity-only', action='store_true', default=None,
                   help='Keep all cone embeddings and inter-cone connections, omit local netlist JSON')
    a = p.parse_args()
    if not math.isfinite(a.contrastive_weight) or a.contrastive_weight < 0 or not math.isfinite(a.temperature) or a.temperature <= 0:
        p.error('Expected finite contrastive-weight >= 0 and temperature > 0')
    if a.epochs < 1 or a.grad_accum_steps < 1 or min(a.consistency_weight, a.rank_weight) < 0: raise ValueError('Invalid training arguments')
    if a.lr is None: a.lr = 1e-4 if a.stage == 'align' else 1e-5
    if a.stage == 'align' and (a.alignment_lr is not None or a.ranking_lr is not None):
        p.error('--alignment-lr and --ranking-lr apply only to finetune')
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in (a.lr, a.alignment_lr, a.ranking_lr)):
        p.error('Learning rates must be finite and positive')
    world, rank = int(os.getenv('WORLD_SIZE','1')), int(os.getenv('RANK','0'))
    if world > 1:
        if a.device.startswith('cuda'):
            torch.cuda.set_device(int(os.environ['LOCAL_RANK'])); a.device = f"cuda:{os.environ['LOCAL_RANK']}"
        dist.init_process_group('nccl' if a.device.startswith('cuda') else 'gloo')
    torch.manual_seed(a.seed)
    rows, valid = read_groups(a.data,'train'), read_groups(a.data,'validation')
    if not rows or not valid: raise ValueError('Need train and validation groups for best-checkpoint selection')
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    if state.get('pretraining_objective') != 'masked_nodes_directed_edges': raise ValueError('Requires SSL encoder lineage')
    encoder = GraphEncoder(**state['encoder_config']); encoder.load_state_dict(state['encoder'])
    if graph(rows[0]['members'][0], 'cpu')[0].shape[1] != encoder.config['input_dim']: raise ValueError('GNN input dimension mismatch')
    if a.stage == 'finetune':
        if state.get('group_format') != FORMAT or state['config']['stage'] != 'align': raise ValueError('Requires group alignment checkpoint')
        if state['config']['model'] != a.model: raise ValueError('Base model must match alignment')
        if any(state[k] != rows[0][k] for k in ('graph_schema','vocabulary_sha256')): raise ValueError('Dataset contract mismatch')
    elif state.get('group_format') or state['config']['stage'] != 'pretrain':
        raise ValueError('Group alignment starts from SSL, not old task-specific alignment')
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    decoder = AutoModelForCausalLM.from_pretrained(a.model)
    decoder.requires_grad_(a.stage == 'finetune'); decoder.config.use_cache = False
    if a.gradient_checkpointing:
        decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if a.stage == 'finetune':
        previous = state['config'].get('connectivity_only', False)
        if a.connectivity_only and not previous:
            raise ValueError('Prompt mode must match alignment')
        a.connectivity_only = previous
    a.connectivity_only = bool(a.connectivity_only)
    if a.consistency_mode is None:
        a.consistency_mode = state['config'].get('consistency_mode', 'global') if a.stage == 'finetune' else 'local'
    if a.contrastive_weight and a.consistency_mode != 'local':
        p.error('Contrastive training requires --consistency-mode local')
    model = GroupCircuitLM(encoder, decoder, connectivity_only=a.connectivity_only,
                           checkpoint_tasks=a.gradient_checkpointing, consistency_mode=a.consistency_mode)
    if a.stage == 'finetune': model.load_state_dict(state['heads'], strict=False)
    model.to(a.device)
    wrapped = DDP(model, device_ids=[torch.cuda.current_device()] if a.device.startswith('cuda') else None) if world > 1 else model
    optimizer = build_optimizer(model, a.stage, a.lr, a.alignment_lr, a.ranking_lr)
    a.learning_rates = {group['name']: group['lr'] for group in optimizer.param_groups}
    sampler = DistributedSampler(rows, num_replicas=world, rank=rank, seed=a.seed)
    out = Path(a.output)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if (out/'model.pt').exists(): raise ValueError('Use a new output directory')
        print(json.dumps(dict(stage=a.stage,learning_rates=a.learning_rates,consistency_mode=a.consistency_mode,contrastive_weight=a.contrastive_weight,temperature=a.temperature,world_size=world,effective_group_batch_size=world*a.grad_accum_steps,
                              trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad))),flush=True)
    best = float('inf')
    names = ['loss','function_loss','implementation_loss','consistency_loss','ranking_loss']
    if a.consistency_mode == 'local': names.append('changed_registers')
    if a.contrastive_weight:
        names.extend(['contrastive_loss','contrastive_registers','contrastive_coverage','within_design_margin'])
    def forward(row, training):
        with torch.autocast(device_type=torch.device(a.device).type,dtype=torch.bfloat16,enabled=a.precision=='bf16'):
            return (wrapped if training else model)(row,tokenizer,a.device,a.max_length,a.consistency_weight,a.rank_weight,a.contrastive_weight,a.temperature)
    for epoch in range(a.epochs):
        model.train(); encoder.eval()
        if a.stage == 'align': decoder.eval()
        sampler.set_epoch(epoch); indices = list(sampler); total = 0.
        covered = 0.
        optimizer.zero_grad(set_to_none=True)
        for step, index in enumerate(indices):
            count = min(a.grad_accum_steps,len(indices)-(step//a.grad_accum_steps)*a.grad_accum_steps)
            update = (step+1)%a.grad_accum_steps==0 or step+1==len(indices)
            with wrapped.no_sync() if world>1 and not update else nullcontext():
                result = forward(rows[index],True)
                loss = result['loss']
                if a.contrastive_weight:
                    covered += result['contrastive_coverage'].item()
                del result
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                (loss/count).backward()
            if update:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();optimizer.zero_grad(set_to_none=True)
            total += loss.item()
        model.eval(); sums = [0.]*len(names)
        with torch.no_grad():
            for i in range(rank,len(valid),world):
                result=forward(valid[i],False)
                for j,k in enumerate(names): sums[j]+=result[k].item()
        stats=torch.tensor([total,len(indices),*sums,covered,len(valid[rank::world])],dtype=torch.float64,device=a.device)
        if world>1: dist.all_reduce(stats)
        score=(stats[2]/stats[-1]).item()
        if rank==0:
            log=dict(epoch=epoch,train_loss=(stats[0]/stats[1]).item(),**{'validation_'+k:(stats[2+j]/stats[-1]).item() for j,k in enumerate(names)})
            if a.contrastive_weight:
                log['train_contrastive_coverage'] = (stats[-2]/stats[1]).item()
                coverage = log['validation_contrastive_coverage']
                log['validation_within_design_margin'] = log['validation_within_design_margin']/coverage if coverage else None
            print(json.dumps(log),flush=True)
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(log)+'\n')
            if score<best:
                best=score
                saved=dict(group_format=FORMAT,config=vars(a),encoder_config=encoder.config,encoder=encoder.state_dict(),
                           pretraining_objective='masked_nodes_directed_edges',epoch=epoch,validation_loss=score,
                           graph_schema=rows[0]['graph_schema'],vocabulary_sha256=rows[0]['vocabulary_sha256'],
                           heads={k:v for k,v in model.state_dict().items() if not k.startswith(('encoder.','decoder.'))})
                tokenizer.save_pretrained(out/'tokenizer')
                if a.stage=='finetune': decoder.save_pretrained(out/'llm',safe_serialization=True)
                torch.save(saved,out/'model.pt')
        if world>1: dist.barrier()
    if world>1: dist.destroy_process_group()

if __name__=='__main__': main()
