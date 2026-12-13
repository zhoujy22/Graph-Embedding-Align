"""Offline CLI regression: stage boundaries, full weights, and portable inference.
Set CIRCUIT_TEST_DDP=1 to run training with two CPU/Gloo workers.
"""
import json
import os
from pathlib import Path
import subprocess
import socket
import sys
import tempfile
import unittest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM


class FullFinetuneTest(unittest.TestCase):
    def test_training_and_portable_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / 'base'
            tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, '[EOS]': 1, 'counter': 2}, unk_token='[UNK]'))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', eos_token='[EOS]')
            tok.chat_template = "{% for message in messages %}{{ message['role'] + '\n' + message['content'] + '[EOS]\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant\n' }}{% endif %}"
            tok.save_pretrained(base)
            original = Qwen2ForCausalLM(Qwen2Config(vocab_size=3, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                max_position_embeddings=1024, eos_token_id=1, pad_token_id=1, tie_word_embeddings=True))
            original.save_pretrained(base)
            data = root / 'data.jsonl'
            rows = [dict(id=str(i), design_group=str(i), split='train' if i < 5 else 'validation' if i == 5 else 'test',
                         x=[[1., 0., 0.], [0., 1., 0.], [1., 0., 1.]], edge_index=[[0, 1], [1, 2]],
                         vocabulary_size=2, task1='counter') for i in range(7)]
            data.write_text('\n'.join(json.dumps(r) for r in rows))
            env = dict(os.environ, HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1')
            def run(args):
                result = subprocess.run([sys.executable] + args, env=env, text=True, capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return result.stdout
            launcher = []
            if os.getenv('CIRCUIT_TEST_DDP') == '1':
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', 0))
                    port = sock.getsockname()[1]
                launcher = ['-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=2',
                            '--master_addr=127.0.0.1', f'--master_port={port}']
            for stage, checkpoint in [('pretrain', None), ('align', 'pretrain'), ('finetune', 'align')]:
                args = launcher + ['-m', 'circuit_repr.train', '--stage', stage, '--data', str(data),
                    '--model', str(base), '--output', str(root / stage), '--hidden', '16', '--gnn-layers', '1',
                    '--heads', '2', '--dropout', '0', '--epochs', '2', '--lr', '.001', '--grad-accum-steps', '2']
                if checkpoint: args += ['--checkpoint', str(root / checkpoint / 'model.pt')]
                if stage == 'finetune': args += ['--gradient-checkpointing']
                log = run(args)
                self.assertIn('validation_loss', log)
            align = torch.load(root / 'align/model.pt', weights_only=True)
            tuned = torch.load(root / 'finetune/model.pt', weights_only=True)
            for key in align['encoder']:
                torch.testing.assert_close(align['encoder'][key], tuned['encoder'][key], rtol=0, atol=0)
            self.assertTrue(any(not torch.equal(align['projector'][k], tuned['projector'][k]) for k in align['projector']))
            restored = Qwen2ForCausalLM.from_pretrained(root / 'finetune/llm')
            for key in ['model.embed_tokens.weight', 'model.layers.0.self_attn.q_proj.weight',
                        'model.layers.0.mlp.up_proj.weight', 'model.layers.0.input_layernorm.weight']:
                self.assertFalse(torch.equal(original.state_dict()[key], restored.state_dict()[key]), key)
            base.rename(root / 'unavailable-base')
            predictions = run(['-m', 'circuit_repr.infer', '--checkpoint', str(root / 'finetune/model.pt'),
                               '--data', str(data), '--task', 'task1'])
            self.assertEqual(json.loads(predictions)['id'], '6')


if __name__ == '__main__': unittest.main()
