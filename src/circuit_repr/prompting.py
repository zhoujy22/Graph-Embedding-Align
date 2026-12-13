"""One chat-template path for training and generation; no tokenizer vocabulary edits."""
import torch

PROMPT_FORMAT = 'circuit_user_chat_v1'
SLOT = '[[CIRCUIT_EMBEDDING_SLOT]]'
SYSTEM_PROMPT = (
    'You are a digital circuit analysis assistant. '
    'The user provides a circuit graph encoded as continuous embeddings between '
    '<circuit> and </circuit>. Use this representation to answer the requested task. '
    'Do not invent details that are not supported by the circuit.'
)


def chat_tokens(tokenizer, task_prompt, device, answer=None, max_length=1024, circuit_tokens=8):
    if not getattr(tokenizer, 'chat_template', None):
        raise ValueError('A tokenizer with a native chat_template is required')
    messages = [dict(role='system', content=SYSTEM_PROMPT),
                dict(role='user', content=f'Circuit representation:\n<circuit>\n{SLOT}\n</circuit>\n\nTask:\n{task_prompt}')]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if rendered.count(SLOT) != 1: raise ValueError('Chat template must preserve exactly one circuit slot')
    before, after = rendered.split(SLOT)
    left = tokenizer.encode(before, add_special_tokens=False)
    right = tokenizer.encode(after, add_special_tokens=False)
    prompt_ids = left + right
    target = []
    if answer is not None:
        full = tokenizer.apply_chat_template(messages + [dict(role='assistant', content=answer)],
                                             tokenize=False, add_generation_prompt=False)
        if not full.startswith(rendered):
            raise ValueError('Template assistant prefix differs between training and generation')
        target = tokenizer.encode(full[len(rendered):], add_special_tokens=False)
        if not target: raise ValueError('Empty assistant target')
    if len(prompt_ids) + len(target) + circuit_tokens > max_length:
        raise ValueError('Chat plus circuit tokens exceeds max_length; increase --max-length. No answer is silently truncated.')
    ids = torch.tensor([prompt_ids + target], dtype=torch.long, device=device)
    labels = None
    if answer is not None:
        labels = ids.clone(); labels[:, :len(prompt_ids)] = -100
    return ids, labels, len(left)
