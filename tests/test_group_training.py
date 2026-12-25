"""Offline whole-group import, causal scoring, training and inference regression."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from circuit_repr.model import GraphEncoder
from circuit_repr.group_model import GroupCircuitLM, listwise_loss, implementation_prompt
from circuit_repr.ranking import OBJECTIVES, tiers, tier_ranks


def script(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[1]/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def tiny():
    tokenizer=Tokenizer(models.WordLevel({'[UNK]':0,'[EOS]':1,'counter':2,'adder':3},unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',eos_token='[EOS]')
    tok.chat_template="{% for message in messages %}{{ message['role'] + '\n' + message['content'] + '[EOS]\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant\n' }}{% endif %}"
    decoder=Qwen2ForCausalLM(Qwen2Config(vocab_size=4,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=1024,eos_token_id=1,pad_token_id=1))
    return tok,decoder



def netlist(i=0):
    cells={'op':{'type':'a','parameters':{'WIDTH':str(i+1)},'connections':{'A':[2],'Y':[3]},'port_directions':{'A':'input','Y':'output'}}}
    if i:
        cells['op']['connections']['Y']=[4]
        cells['extra']={'type':'b','parameters':{},'connections':{'A':[4],'Y':[3]},'port_directions':{'A':'input','Y':'output'}}
    return {'modules':{'top':{'ports':{'a':{'direction':'input','bits':[2]},'y':{'direction':'output','bits':[3]}},'cells':cells}}}


class GroupTests(unittest.TestCase):
    def test_group_learning_rates(self):
        from circuit_repr.train_group import build_optimizer
        _, decoder = tiny()
        model = GroupCircuitLM(GraphEncoder(3,16,1,2,0), decoder)
        def check(optimizer, rates):
            assigned = {}
            for group in optimizer.param_groups:
                for param in group['params']:
                    self.assertNotIn(id(param), assigned)
                    assigned[id(param)] = group['lr']
            self.assertEqual(set(assigned), {id(p) for p in model.parameters() if p.requires_grad})
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertAlmostEqual(assigned[id(param)], rates[name.split('.')[0]])
        modules = ['function_head','implementation_head','projector']
        check(build_optimizer(model,'finetune',1e-5),
              dict(dict.fromkeys(modules,2e-5), decoder=1e-5,ranking_head=1e-4))
        check(build_optimizer(model,'finetune',1e-5,3e-5,5e-5),
              dict(dict.fromkeys(modules,3e-5), decoder=1e-5,ranking_head=5e-5))
        decoder.requires_grad_(False)
        check(build_optimizer(model,'align',1e-4), dict.fromkeys(modules+['ranking_head'],1e-4))

    def test_register_boundary_and_feedback(self):
        from circuit_repr.cones import extract_cones
        net={'modules':{'top':{'ports':{'clk':{'direction':'input','bits':[2]},'a':{'direction':'input','bits':[3]},'y':{'direction':'output','bits':[5]}},
            'cells':{'r0':{'type':'$dff','parameters':{},'connections':{'D':[3],'Q':[4],'CLK':[2]},'port_directions':{'D':'input','Q':'output','CLK':'input'}},
                     'r1':{'type':'$dff','parameters':{},'connections':{'D':[4],'Q':[5],'CLK':[2]},'port_directions':{'D':'input','Q':'output','CLK':'input'}}}}}}
        vocab={'$dff':0,'[PORT_INPUT]':1,'[PORT_OUTPUT]':2}
        base=extract_cones(net,vocab)
        self.assertEqual(base['cones'][1]['sources'],['C0'])
        from circuit_repr.cones import register_endpoints
        with tempfile.TemporaryDirectory() as folder:
            legacy = copy.deepcopy(base)
            for c in legacy['cones']: del c['endpoint']
            (Path(folder)/'design_yosys_netlist.json').write_text(json.dumps(net))
            member = dict(graph_path=str(Path(folder)/'graph.npz'))
            self.assertEqual(register_endpoints(member,legacy),{'cell::r0':0,'cell::r1':1})
        changed=copy.deepcopy(net);changed['modules']['top']['cells']['r0']['connections']['D']=['1']
        other=extract_cones(changed,vocab)
        self.assertNotEqual(base['cones'][0]['key'],other['cones'][0]['key'])
        self.assertEqual(base['cones'][1]['key'],other['cones'][1]['key'])
        changed['modules']['top']['cells']['r0']['connections']['D']=[4]
        feedback=extract_cones(changed,vocab)['cones'][0]
        self.assertEqual(feedback['sources'],['C0'])
        self.assertEqual(len(feedback['x']),2)
        self.assertEqual(feedback['edge_index'],[[1],[0]])

    def test_chunked_answer_matches_full_causal_loss(self):
        _, decoder = tiny()
        decoder.requires_grad_(False).eval()
        model = GroupCircuitLM(GraphEncoder(5,16,1,2,0),decoder,checkpoint_tasks=True)
        embeds = torch.randn(1, 321, 16, requires_grad=True)
        labels = torch.randint(0, 4, (1,321))
        labels[:, :151] = -100
        args = dict(inputs_embeds=embeds, attention_mask=torch.ones_like(labels), labels=labels)
        ref = decoder(**args).loss
        grad = torch.autograd.grad(ref, embeds)[0]
        sizes = []
        hook = decoder.get_output_embeddings().register_forward_pre_hook(
            lambda module, inputs: sizes.append(inputs[0].shape[-2]))
        loss, _ = model.task_loss(args, 150)
        torch.testing.assert_close(loss, ref)
        torch.testing.assert_close(torch.autograd.grad(loss, embeds)[0], grad)
        hook.remove()
        self.assertLessEqual(max(sizes),128)

    def test_changed_register_consistency(self):
        from circuit_repr.group_model import local_consistency
        def cone(name, key):
            return dict(endpoint='cell::'+name, key=key, endpoint_index=0, attributes=[dict(type='$dff')])
        a = torch.tensor([[1.,0.],[0.,1.]], requires_grad=True)
        b = torch.tensor([[0.,1.],[0.,1.]], requires_grad=True)
        original = (a, dict(cones=[cone('r','a'),cone('same','b')]))
        edited = (b, dict(cones=[cone('same','b'),cone('r','c')]))
        loss, n = local_consistency([original, edited, original], [{}, {}, {}])
        self.assertEqual(n, 1)
        torch.testing.assert_close(loss, torch.tensor(1.))
        loss.backward()
        self.assertGreater(a.grad[0].abs().sum(),0)
        self.assertEqual(a.grad[1].abs().sum(),0)
        self.assertEqual(b.grad[0].abs().sum(),0)
        self.assertEqual(local_consistency([original,original],[{},{}])[1],0)

    def test_within_design_contrast(self):
        from circuit_repr.group_model import within_design_contrast
        a = torch.tensor([1.,0.], requires_grad=True)
        b = torch.tensor([1.,0.], requires_grad=True)
        c = torch.tensor([0.,1.], requires_grad=True)
        endpoints = {'r':{'a':a,'b':b}, 'other':{'c':c}, 'copy':{'c':c}, 'alias':{'a':a}}
        loss, count, margin = within_design_contrast(endpoints, 1.)
        self.assertEqual(count, 1)
        torch.testing.assert_close(margin, torch.tensor(1.))
        torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor(-1.)))
        loss.backward()
        self.assertGreater(c.grad[0], 0)
        self.assertGreater(a.grad[1], 0)
        endpoints['r']['d'] = a
        multi, _, _ = within_design_contrast(endpoints, 1.)
        torch.testing.assert_close(multi, torch.log(2 + torch.exp(torch.tensor(-1.))))
        zero, count, _ = within_design_contrast({'r':endpoints['r'], 'alias':{'a':a}}, .07)
        self.assertEqual((zero.item(), count), (0., 0))

    def test_order_and_ties(self):
        self.assertEqual(tiers([1,1.05,1.1],-1,.06),[[0,1],[2]])
        self.assertEqual(tier_ranks([[0,1],[2]],3),[.5,.5,2])
        ranks=torch.tensor([[0.,2.],[1.,1.],[2.,0.]])
        self.assertLess(listwise_loss(-ranks,ranks),1e-6)
        self.assertGreater(listwise_loss(ranks,ranks),.5)
        torch.testing.assert_close(listwise_loss(ranks,ranks),listwise_loss(ranks[[2,0,1]],ranks[[2,0,1]]))

    def test_causal_scoring_and_gradients(self):
        from circuit_repr.cones import extract_cones
        with tempfile.TemporaryDirectory() as tmp:
            tok,decoder=tiny();model=GroupCircuitLM(GraphEncoder(5,16,1,2,0),decoder).eval()
            row=dict(function='counter',clock_period_ns=1.,members=[],target_ranks={k:[0.,1.] for k in OBJECTIVES})
            for i in range(2):
                path=Path(tmp)/f'{i}.json';path.write_text(json.dumps(extract_cones(netlist(i),{'a':0,'b':1,'[PORT_INPUT]':2,'[PORT_OUTPUT]':3})))
                row['members'].append(dict(id=str(i),cone_path=str(path),task2='counter' if i==0 else 'adder'))
            shared,variants,_=model.representations(row,'cpu')
            representations=[]
            for answer in ('counter','adder adder',None):
                args,index=model.assemble(variants[0],tok,implementation_prompt(row),'cpu',answer,4096)
                representations.append(decoder(**args,output_hidden_states=True).hidden_states[-1][0,index])
            for h in representations[1:]:torch.testing.assert_close(h,representations[0])
            shuffled=copy.deepcopy(row);shuffled['members'].reverse()
            other,other_variants,_=model.representations(shuffled,'cpu')
            torch.testing.assert_close(shared[0][0],other[1][0])
            self.assertGreater(model.cone_cache.hits,0)
            losses=model(row,tok,'cpu',4096);losses['loss'].backward()
            self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
            for module in [model.function_head,model.implementation_head,model.projector,model.ranking_head,model.decoder]:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))

    def test_import_cli_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'export';source.mkdir();vocab={'a':0,'b':1,'[PORT_INPUT]':2,'[PORT_OUTPUT]':3}
            (source/'vocabulary.json').write_text(json.dumps(vocab))
            (source/'tolerances.json').write_text(json.dumps(dict(reviewed=True,metrics={k:dict(absolute=0.,relative=0.) for k in OBJECTIVES})))
            (source/'clock.sdc').write_text('create_clock -name clk -period 1.0 [get_ports clk]\n')
            records=[];groups=[]
            for split in ('train','validation','test'):
                members=[]
                for i in range(3):
                    mid=split+str(i);np.savez(source/(mid+'.npz'),node_token_id=np.array([0,1]),node_is_register=np.array([0,i%2]),edge_index=np.array([[0],[1]]))
                    artifact=source/mid;artifact.mkdir();(artifact/'design_yosys_netlist.json').write_text(json.dumps(netlist(i)))
                    (source/(mid+'.npz')).rename(artifact/'graph.npz')
                    records.append(dict(id=mid,design_group=split,baseline_id=split,split=split,graph_path=mid+'/graph.npz',
                        graph_fingerprint=mid,graph_schema='test_v1',vocabulary_size=4,input_dim=5,task1='counter',task2='counter' if i==0 else 'adder'))
                    members.append(dict(id=mid,metrics={k:float(i+1) for k in OBJECTIVES}))
                groups.append(dict(id=split+'/cone_a',design_group=split,split=split,sdc_path='clock.sdc',members=members[:2]))
                groups.append(dict(id=split+'/cone_b',design_group=split,split=split,sdc_path='clock.sdc',members=[members[0],members[2]]))
            for name,rows in [('records',records),('ranking_groups',groups)]:
                (source/(name+'.jsonl')).write_text('\n'.join(json.dumps(r) for r in rows))
            importer=script('import_equivalent_dataset');out=root/'imported'
            report=importer.import_dataset(source,out,source/'vocabulary.json');self.assertEqual(report['groups'],3)
            from circuit_repr.group_model import read_groups
            rows=read_groups(out/'groups.jsonl','test');row=rows[0]
            self.assertEqual(row['target_tiers']['area_um2'],[[0],[1],[2]])
            self.assertEqual(row['target_tiers']['design_setup_slack_ns'],[[2],[1],[0]])
            tok,decoder=tiny();base=root/'base';tok.save_pretrained(base);decoder.save_pretrained(base)
            enc=GraphEncoder(5,16,1,2,0)
            torch.save(dict(encoder_config=enc.config,encoder=enc.state_dict(),pretraining_objective='masked_nodes_directed_edges',config=dict(stage='pretrain')),root/'ssl.pt')
            env=dict(os.environ,OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
            def run(args):
                r=subprocess.run([sys.executable]+args,env=env,text=True,capture_output=True,timeout=120)
                self.assertEqual(r.returncode,0,r.stdout+r.stderr);return r.stdout
            launcher=[]
            if os.getenv('CIRCUIT_TEST_DDP')=='1':
                import socket
                with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
                launcher=['-m','torch.distributed.run','--nnodes=1','--nproc_per_node=2','--master_addr=127.0.0.1',f'--master_port={port}']
            for stage,checkpoint in [('align',root/'ssl.pt'),('finetune',root/'align/model.pt')]:
                run(launcher+['-m','circuit_repr.train_group','--stage',stage,'--data',str(out/'groups.jsonl'),'--checkpoint',str(checkpoint),
                    '--model',str(base),'--output',str(root/stage),'--epochs','1','--gradient-checkpointing'] + (['--connectivity-only','--rank-weight','0','--contrastive-weight','0.1','--temperature','0.07'] if stage=='align' else []))
            tuned=torch.load(root/'finetune/model.pt',weights_only=True)
            self.assertTrue(tuned['config']['connectivity_only'])
            self.assertEqual(tuned['config']['learning_rates'], dict(decoder=1e-5,alignment=2e-5,ranking=1e-4))
            restored=Qwen2ForCausalLM.from_pretrained(root/'finetune/llm')
            self.assertFalse(torch.equal(restored.model.layers[0].self_attn.q_proj.weight,decoder.model.layers[0].self_attn.q_proj.weight))
            for k,v in enc.state_dict().items():torch.testing.assert_close(tuned['encoder'][k],v,rtol=0,atol=0)
            base.rename(root/'base_removed')
            predictions=root/'predictions.jsonl'
            run(['-m','circuit_repr.infer_group','--checkpoint',str(root/'finetune/model.pt'),'--data',str(out/'groups.jsonl'),
                 '--output',str(predictions),'--max-new-tokens','3'])
            pred=json.loads(predictions.read_text());self.assertEqual(len(pred['members']),3)
            self.assertEqual(set(pred['rankings']),set(OBJECTIVES))
            evaluator=script('evaluate_group')
            for k in OBJECTIVES:pred['rankings'][k]=[[row['members'][i]['id'] for i in t] for t in row['target_tiers'][k]]
            metrics=evaluator.evaluate(rows,[pred]);self.assertEqual(metrics['metrics']['area_um2']['group_exact_accuracy'],1.)
            pred['rankings']['area_um2']=[['test0']]
            self.assertEqual(evaluator.evaluate(rows,[pred])['metrics']['area_um2']['group_exact_accuracy'],0.)
            self.assertEqual(evaluator.evaluate(rows,[])['metrics']['power_mW']['group_macro_relation_accuracy'],0.)
            # New Hugging Face layout stores tables under train/validation folders.
            for kind,items in [('records',records),('ranking_groups',groups)]:
                (source/(kind+'.jsonl')).unlink()
                for split in ('train','validation','test'):
                    folder=source/split;folder.mkdir(exist_ok=True)
                    (folder/(kind+'.jsonl')).write_text('\n'.join(json.dumps(r) for r in items if r['split']==split))
            partitioned=root/'partitioned'
            by_folder=importer.import_dataset(source,partitioned,source/'vocabulary.json')
            self.assertEqual(by_folder['groups'],3)
            invalid=source/'train'/'records.jsonl'
            old=invalid.read_text();invalid.write_text(json.dumps(dict(records[0],split='validation'))+'\n'+old)
            with self.assertRaisesRegex(ValueError,'Folder/split mismatch'):
                importer.import_dataset(source,root/'invalid_folder',source/'vocabulary.json')
            invalid.write_text(old)
            for kind,items in [('records',records),('ranking_groups',groups)]:
                for split in ('train','validation','test'):(source/split/(kind+'.jsonl')).unlink()
                (source/(kind+'.jsonl')).write_text('\n'.join(json.dumps(r) for r in items))
            # Published dataset has train/validation only; preserve its assignment and provenance.
            for r in records+groups:
                if r['split']=='test':r['split']='validation'
            for name,items in [('records',records),('ranking_groups',groups)]:
                (source/(name+'.jsonl')).write_text('\n'.join(json.dumps(r) for r in items))
            source_manifest=dict(seed=99,families={'train':'train','validation':'validation','test':'validation'})
            (source/'split_manifest.json').write_text(json.dumps(source_manifest))
            preserved=root/'preserved'
            summary=importer.import_dataset(source,preserved,source/'vocabulary.json')
            self.assertEqual(summary['splits']['test']['groups'],0)
            self.assertEqual(summary['splits']['validation']['groups'],2)
            split_record=json.loads((preserved/'split_manifest.json').read_text())
            self.assertEqual(split_record['mode'],'preserved')
            self.assertEqual(split_record['source_manifest'],source_manifest)
            with self.assertRaisesRegex(ValueError,'all-train'):
                importer.import_dataset(source,root/'resplit',source/'vocabulary.json',1,0)
            source_manifest['families']['test']='train'
            (source/'split_manifest.json').write_text(json.dumps(source_manifest))
            with self.assertRaisesRegex(ValueError,'split_manifest disagrees'):
                importer.import_dataset(source,root/'mismatch',source/'vocabulary.json')
            records[0]['task1']='different';(source/'records.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
            with self.assertRaisesRegex(ValueError,'Function descriptions differ'):importer.import_dataset(source,root/'bad',source/'vocabulary.json')

if __name__=='__main__':unittest.main()
