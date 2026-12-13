"""Independent endpoint credentials for the text judge and embedding service."""
import os
from pathlib import Path


def judge_settings(path='.env.gpt-score'):
    values={}
    if path and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if not line.strip() or line.lstrip().startswith('#'): continue
            key,sep,value=line.partition('=')
            key=key.strip()
            if not sep or key not in {'GPT_SCORE_API_KEY','GPT_SCORE_BASE_URL'}:
                raise ValueError('Invalid judge configuration field')
            values[key]=value.strip().strip('\"\'')
    return {k:os.environ.get(k,values.get(k)) for k in ['GPT_SCORE_API_KEY','GPT_SCORE_BASE_URL']}


def make_clients(metrics, judge_env_file='.env.gpt-score'):
    from openai import OpenAI
    clients={}
    if 'gpt_score' in metrics:
        settings=judge_settings(judge_env_file)
        # Never route a generic provider key to a custom endpoint implicitly.
        if any(settings.values()):
            if not all(settings.values()): raise ValueError('Set both GPT_SCORE_API_KEY and GPT_SCORE_BASE_URL')
            clients['gpt_score']=OpenAI(api_key=settings['GPT_SCORE_API_KEY'],
                base_url=settings['GPT_SCORE_BASE_URL'],timeout=60,max_retries=2)
        else:
            clients['gpt_score']=OpenAI(timeout=60,max_retries=2)
    if 'embedding_similarity' in metrics:
        clients['embedding_similarity']=OpenAI(timeout=60,max_retries=2)
    return clients
