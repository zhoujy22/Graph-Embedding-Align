"""GenEDA-style metrics with explicit coverage and opt-in external evaluation."""
import hashlib
import json
import math
from pathlib import Path

SOURCE_REVISION = '0a19fde3f1c1e56f49a367bf5f1914de84e1c951'
JUDGE_PROMPT = ('You are a professional Verilog designer that needs to evaluate the similarity between two textual functional summaries describing VLSI designs. The first summary is the ground truth description of the circuit, and the second summary is the generated description of the circuit. Please read the following summaries and provide a similarity score between 0 and 1 based on how similar the two summaries are in terms of describing the functionality of the designs, where 0 means completely dissimilar and 1 means identical. Note that you should strictly only output the score without any additional information.')


def lexical_scores(reference, prediction):
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score.rouge_scorer import RougeScorer
    if not prediction.strip(): return dict(bleu=0., rouge1=0., rouge2=0., rougeL=0.)
    rouge = RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True).score(reference, prediction)
    bleu = sentence_bleu([nltk.word_tokenize(reference)], nltk.word_tokenize(prediction),
                        weights=(.25, .25, .25, .25), smoothing_function=SmoothingFunction().method1)
    return {'bleu':bleu, **{k:v.fmeasure for k,v in rouge.items()}}


def parse_judge(text):
    value = float(text.strip())
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Judge must return a finite scalar in [0,1]')
    return value


def cosine(a, b):
    if len(a) != len(b) or not a or not all(math.isfinite(x) for x in a+b):
        raise ValueError('Invalid embedding vectors')
    denom = math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(x*x for x in b))
    if not denom: raise ValueError('Zero-norm embedding')
    return max(-1., min(1., sum(x*y for x,y in zip(a,b))/denom))


def api_score(client, kind, model, reference, prediction, cache_dir, task):
    payload = dict(kind=kind, model=model, reference=reference, prediction=prediction,
                   task=task, prompt=JUDGE_PROMPT if kind=='gpt_score' else None,
                   endpoint=str(client.base_url), temperature=0, version=1)
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    path=Path(cache_dir)/f'{key}.json'; path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): return json.loads(path.read_text())['score']
    if kind=='embedding_similarity':
        response=client.embeddings.create(model=model,input=[reference,prediction])
        vectors=sorted(response.data,key=lambda d:d.index)
        if [v.index for v in vectors] != [0,1]: raise ValueError('Unexpected embedding response indices')
        score=cosine(vectors[0].embedding,vectors[1].embedding)
        raw=None
    else:
        response=client.chat.completions.create(model=model,temperature=0,messages=[
            {'role':'system','content':JUDGE_PROMPT},
            {'role':'user','content':f'(1) Ground truth summary: {reference}\n(2) Generated summary: {prediction}'}])
        raw=response.choices[0].message.content
        score=parse_judge(raw)
    path.write_text(json.dumps({'score':score,'raw_response':raw,'model':model})+'\n')
    return score
