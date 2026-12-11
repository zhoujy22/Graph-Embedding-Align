import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .model import GraphEncoder, CircuitLM
from .data import read_records, graph, PROMPTS

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--adapter')
p.add_argument('--data', required=True)
p.add_argument('--task', choices=['task1', 'task2', 'task3'], default='task1')
p.add_argument('--device', default='cpu')
p.add_argument('--split', choices=['train', 'validation', 'test'], default='test')
a = p.parse_args()
s = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
if 'projector' not in s: raise ValueError('An alignment or LoRA checkpoint is required')
c = s['config']
tokenizer = AutoTokenizer.from_pretrained(c['model'])
decoder = AutoModelForCausalLM.from_pretrained(c['model'])
if c['stage'] == 'lora' and not a.adapter:
    raise ValueError('Supply the matching --adapter directory for LoRA checkpoint')
if a.adapter:
    from peft import PeftModel
    decoder = PeftModel.from_pretrained(decoder, a.adapter)
if 'encoder_config' not in s: raise ValueError('Old encoder checkpoint: retrain with Transformer encoder')
model = CircuitLM(GraphEncoder(**s['encoder_config']), decoder, c['hidden'])
model.encoder.load_state_dict(s['encoder']); model.projector.load_state_dict(s['projector'])
model.to(a.device).eval()
for row in read_records(a.data, a.split):
    x, edges = graph(row, a.device)
    ids = tokenizer(PROMPTS[a.task] + '\nAnswer:\n', add_special_tokens=False, return_tensors='pt').input_ids.to(a.device)
    result = model.generate(x, edges, ids, max_new_tokens=256, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    print(json.dumps({'id': row['id'], 'task': a.task,
                      'prediction': tokenizer.decode(result[0], skip_special_tokens=True)}, ensure_ascii=False))
