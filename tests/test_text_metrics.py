import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from circuit_repr.text_metrics import lexical_scores,parse_judge,cosine,api_score

class TextMetricTest(unittest.TestCase):
    def test_exact_empty_and_invalid_scores(self):
        text='The counter increments on every rising clock edge.'
        for v in lexical_scores(text,text).values(): self.assertAlmostEqual(v,1.)
        self.assertTrue(all(v==0 for v in lexical_scores(text,'').values()))
        for v in ['nan','1.1','-0.1','Score: 0.8']:
            with self.assertRaises(ValueError): parse_judge(v)
        self.assertAlmostEqual(cosine([1.,0.],[0.,1.]),0.)

    def test_mock_api_and_content_addressed_cache(self):
        class Endpoint:
            def __init__(self):self.calls=0
            def create(self,**kwargs):
                self.calls+=1
                if 'input' in kwargs:
                    return S(data=[S(index=1,embedding=[1.,0.]),S(index=0,embedding=[1.,0.])])
                return S(choices=[S(message=S(content='0.75'))])
        e=Endpoint();client=S(base_url='https://example.invalid',embeddings=e,chat=S(completions=e))
        with tempfile.TemporaryDirectory() as d:
            for _ in range(2):self.assertEqual(api_score(client,'gpt_score','mock','ref','pred',d,'task1'),.75)
            self.assertEqual(e.calls,1)
            self.assertEqual(api_score(client,'embedding_similarity','mock','ref','pred',d,'task1'),1.)
            api_score(client,'gpt_score','mock','ref','changed',d,'task1')
            self.assertEqual(e.calls,3)

    def test_cli_missing_and_id_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); data=root/'refs.jsonl'; pred=root/'pred.jsonl'; out=root/'metrics.json'
            data.write_text(json.dumps({'id':'a','split':'test','task1':'A clock drives a register.'})+'\n')
            pred.write_text('')
            cmd=[sys.executable,'scripts/evaluate_text.py','--data',str(data),'--predictions',str(pred),
                 '--task','task1','--output',str(out)]
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            subprocess.run(cmd+['--allow-missing'],check=True,capture_output=True)
            report=json.loads(out.read_text());self.assertEqual(report['metrics']['bleu']['mean'],0.)
            self.assertEqual(report['missing'],1)
            pred.write_text(json.dumps({'id':'other','task':'task1','prediction':'x'})+'\n')
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
