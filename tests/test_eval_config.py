import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from circuit_repr.eval_config import judge_settings,make_clients

class ConfigTest(unittest.TestCase):
    def test_isolation_and_precedence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'env';p.write_text('GPT_SCORE_API_KEY=judge-secret\nGPT_SCORE_BASE_URL=https://judge.invalid/v1\n')
            with patch.dict(os.environ,{'OPENAI_API_KEY':'embed-secret','OPENAI_BASE_URL':'https://embed.invalid/v1'},clear=True):
                with patch('openai.OpenAI') as factory:
                    make_clients(['gpt_score','embedding_similarity'],str(p))
                    first,second=factory.call_args_list
                    self.assertEqual(first.kwargs['api_key'],'judge-secret')
                    self.assertEqual(first.kwargs['base_url'],'https://judge.invalid/v1')
                    self.assertNotIn('api_key',second.kwargs)
                with patch.dict(os.environ,{'GPT_SCORE_API_KEY':'override'}):
                    self.assertEqual(judge_settings(str(p))['GPT_SCORE_API_KEY'],'override')
    def test_partial_configuration_rejected(self):
        with patch.dict(os.environ,{'GPT_SCORE_BASE_URL':'https://judge.invalid/v1'},clear=True):
            with self.assertRaises(ValueError): make_clients(['gpt_score'],None)
