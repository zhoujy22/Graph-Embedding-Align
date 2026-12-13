import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .model import GraphEncoder, CircuitLM
from .data import read_records, graph, PROMPTS
from .prompting import chat_tokens, PROMPT_FORMAT

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--data', required=True)
p.add_argument('--task', choices=['task1', 'task2', 'task3'], default='task1')
p.add_argument('--device', default='cpu')
p.add_argument('--split', choices=['train', 'validation', 'test'], default='test')
a = p.parse_args()
s = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
if 'projector' not in s: raise ValueError('An alignment or full fine-tuning checkpoint is required')
if s.get('prompt_format') != PROMPT_FORMAT: raise ValueError('Old prompt format: retrain alignment/fine-tuning')
c = s['config']
root = Path(a.checkpoint).resolve().parent
if c['stage'] == 'lora':
    raise ValueError('Legacy LoRA checkpoints are unsupported; train stage finetune from alignment')
source = root / 'llm' if c['stage'] == 'finetune' else c['model']
if c['stage'] == 'finetune' and not Path(source).is_dir():
    raise ValueError('Missing llm/ directory; copy the complete fine-tuning output folder')
tokenizer = AutoTokenizer.from_pretrained(root / 'tokenizer')
decoder = AutoModelForCausalLM.from_pretrained(source)
if 'encoder_config' not in s: raise ValueError('Old encoder checkpoint: retrain with Transformer encoder')
model = CircuitLM(GraphEncoder(**s['encoder_config']), decoder, c['hidden'])
model.encoder.load_state_dict(s['encoder']); model.projector.load_state_dict(s['projector'])
model.to(a.device).eval()
for row in read_records(a.data, a.split):
    x, edges = graph(row, a.device)
    ids, _, position = chat_tokens(tokenizer, PROMPTS[a.task], a.device, max_length=c.get('max_length', 1024), circuit_tokens=model.prefix_tokens)
    result = model.generate(x, edges, ids, position, max_new_tokens=256, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    print(json.dumps({'id': row['id'], 'task': a.task,
                      'prediction': tokenizer.decode(result[0], skip_special_tokens=True)}, ensure_ascii=False))
