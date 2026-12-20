"""Load exact official prompts and rating parser from pinned Apache-2.0 snapshots."""
import ast
import math
from pathlib import Path
import re
from . import common as io

OFFICIAL = Path(__file__).resolve().parent/'official'
HASHES = {
    'prompts.py': '661e19c2d13de3f4a185e96d1fd8cb5eed228c7704abfdd731297a1542667f36',
    'llm_eval.py': 'a9047afd3e34a7bdec137fe4b01a3ad113f19f7435619b00c835dd937f2d7442',
    'LICENSE': 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
}


def load():
    for name, h in HASHES.items():
        if io.bytes_sha((OFFICIAL/name).read_bytes()) != h:
            raise ValueError('official source snapshot changed: '+name)
    tree = ast.parse((OFFICIAL/'prompts.py').read_text(encoding='utf-8'))
    strings = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {'emotion_sys', 'emotion_user_input'}:
                strings[name] = ast.literal_eval(node.value)
    tree = ast.parse((OFFICIAL/'llm_eval.py').read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'find_number_in_brackets')
    namespace = {'re': re}
    # Execute only the pinned parser definition, never official CLI/imports/API.
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<official_SD-Eval_parser>', 'exec'), namespace)
    return strings, namespace['find_number_in_brackets']


def specification(model='gpt-4o', expected_model='gpt-4o-2024-11-20'):
    strings, _ = load()
    return dict(version=1, subset='test-emo', request_model=model, expected_response_model=expected_model,
        temperature=0, seed=1337, stream=False, max_tokens='omitted_as_official',
        system_prompt=strings['emotion_sys'], user_template=strings['emotion_user_input'],
        info_transform='str.title', input_fields=['transcript', 'info', 'final_reply'],
        reference_replies_used=False, audio_sent=False, reasoning_sent=False,
        empty_reply='send_empty_string_to_same_judge_keep_denominator',
        score_parser='official_find_number_in_brackets_then_finite_1_to_10_validation',
        official_sources=HASHES, malformed_response='retain_raw_unresolved_no_automatic_rescore',
        final_score='arithmetic_mean_only_when_all1289_have_valid_scores')


def payload(row, spec):
    user = spec['user_template'].format(statement=row['transcript'], info=row['info'].title(), response=row['reply'])
    return dict(model=spec['request_model'], temperature=0, seed=1337, stream=False,
        messages=[dict(role='system', content=spec['system_prompt']), dict(role='user', content=user)])


def response(value, spec):
    if not isinstance(value, dict) or value.get('model') != spec['expected_response_model']:
        raise ValueError('returned model differs from expected pinned response model')
    choices = value.get('choices')
    if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
            or choices[0].get('finish_reason') != 'stop'):
        raise ValueError('expected one complete stop response; no truncated/refused/tool reply')
    message = choices[0].get('message', {})
    if not isinstance(message, dict):
        raise ValueError('missing judge message object')
    text = message.get('content')
    if not isinstance(text, str) or not text.strip() or message.get('refusal'):
        raise ValueError('missing/nontext/refused judge response')
    _, parser = load()
    try:
        score = parser(text)
    except (ValueError, IndexError, TypeError) as exc:
        raise ValueError('official parser could not extract score') from exc
    if score is None or not math.isfinite(score) or not 1 <= score <= 10:
        raise ValueError('official parser result must be finite and within1..10')
    return dict(score=score, rate_details=text, response_model=value['model'], response_id=value.get('id'),
        system_fingerprint=value.get('system_fingerprint'), usage=value.get('usage'), finish_reason='stop')
