import unittest
import torch
from transformers import GPT2Config,GPT2LMHeadModel
from circuit_repr.prompting import chat_tokens,SLOT
from circuit_repr.model import GraphEncoder,CircuitLM

class ChatTokenizer:
    chat_template='test'
    def encode(self,text,**kwargs): return [ord(c)+2 for c in text]
    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=False):
        text=''.join('<start>'+m['role']+'\n'+m['content']+'<end>\n' for m in messages)
        return text+('<start>assistant\n' if add_generation_prompt else '')

class PromptingTest(unittest.TestCase):
    def test_insertion_and_supervision(self):
        tok=ChatTokenizer()
        prompt,_,pos=chat_tokens(tok,'Describe the circuit.','cpu')
        ids,labels,train_pos=chat_tokens(tok,'Describe the circuit.','cpu',answer='A counter.')
        self.assertEqual(pos,train_pos)
        torch.testing.assert_close(ids[:,:prompt.shape[1]],prompt)
        decode=lambda t: ''.join(chr(int(x)-2) for x in t)
        self.assertTrue(decode(prompt[0,:pos]).endswith('<circuit>\n'))
        self.assertTrue(decode(prompt[0,pos:]).startswith('\n</circuit>'))
        self.assertNotIn(SLOT,decode(ids[0]))
        self.assertEqual(decode(ids[labels!=-100]),'A counter.<end>\n')
        m=CircuitLM(GraphEncoder(3,16,heads=4,dropout=0.),GPT2LMHeadModel(GPT2Config(vocab_size=256,n_embd=16,n_layer=1,n_head=2,n_positions=1024)),16,2)
        x=torch.eye(3);edges=torch.tensor([[0,1],[1,2]])
        embeds,mask,expanded=m.assemble(x,edges,ids,pos,labels)
        self.assertEqual(embeds.shape[1],ids.shape[1]+2)
        self.assertTrue((expanded[:,pos:pos+2]==-100).all())
        torch.testing.assert_close(expanded[expanded!=-100],labels[labels!=-100])
        torch.testing.assert_close(embeds[:,:pos],m.decoder.get_input_embeddings()(ids[:,:pos]))
        generated=m.generate(x,edges,prompt,pos,max_new_tokens=2,pad_token_id=0)
        self.assertEqual(generated.shape[1],2)
    def test_missing_template_and_overflow(self):
        t=ChatTokenizer()
        with self.assertRaises(ValueError):chat_tokens(t,'x','cpu',answer='a'*2000)
        t.chat_template=None
        with self.assertRaises(ValueError):chat_tokens(t,'x','cpu')
