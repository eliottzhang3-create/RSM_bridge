"""Original MMAR string_match transferred to all sealed MMAU-Pro MCQs; CPU-only."""
import ast
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import re
from samsone_stage1 import common
from . import registry

POLICY = 'mmar_string_match_transferred_v1'
REFERENCE_SHAS = {
    'a3c57b829e40e67e3f7f0bbe7d54a112ea06ed7a781534241ecc5d3751486198',
    'fb046e16b9c0d2482b5b0698bc242e75a34d24a8165ba2a8f344572e56ee7918',
}


def string_match(answer, prediction, choices):
    def tokenize(text):
        return set(re.findall(r'\b\w+\b', text.lower()))
    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)
    if not prediction_tokens:
        return False
    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)
    cond1 = answer_tokens.issubset(prediction_tokens)
    cond2 = prediction_tokens.isdisjoint(incorrect_tokens)
    return cond1 and cond2


def function_ast(source):
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'string_match']
    if len(functions) != 1:
        raise ValueError('exactly one original string_match function required')
    return ast.dump(functions[0], include_attributes=False)


def verify_reference(path):
    digest = common.file_sha(path)
    if digest not in REFERENCE_SHAS:
        raise ValueError('unregistered existing MMAR scorer SHA256')
    if function_ast(path.read_text(encoding='utf-8-sig')) != function_ast(Path(__file__).read_text(encoding='utf-8')):
        raise ValueError('original MMAR string_match AST differs')
    return dict(status='PASS', reference_sha256=digest, function_ast_equal=True, policy=POLICY,
                official_mmau_pro_score=False, judge_model_required=False)


def calculate(catalog, rows):
    from . import storage
    count = registry.ROWS[registry.BENCHMARK]
    if len(catalog) != count or len(rows) != count or len({s['id'] for s in catalog}) != count:
        raise ValueError('complete unique sealed MCQ coverage required before scoring')
    predictions, metrics = [], {key: defaultdict(lambda: [0, 0]) for key in ('category','audio_count','length_type','choices_count')}
    correct = 0
    for i, (sample, row) in enumerate(zip(catalog, rows)):
        if (sample['row_index'] != i or row.get('row_index') != i or row.get('sample') != sample
                or row.get('record_sha256') != common.sha({k:v for k,v in row.items() if k != 'record_sha256'})):
            raise ValueError('saved scoring record/order/checksum differs')
        generation = row['generation']
        storage.validate_inputs(generation,sample)
        text = generation['generated_text']
        matched = bool(string_match(sample['answer'], text, sample['choices']))
        correct += int(matched)
        item = dict(row_index=i, source_row_index=sample['source_row_index'], id=sample['id'],
            category=sample['category'], answer=sample['answer'], choices=sample['choices'],
            model_output=text, correct=matched, audio_count=len(sample['audio_paths']),
            length_type=str(sample['original_record'].get('length_type')), choices_count=len(sample['choices']),
            empty_answer=not text.strip(), stop_reason=generation['stop_reason'])
        predictions.append(item)
        for key, groups in metrics.items():
            value = str(item[key]); groups[value][0] += int(matched); groups[value][1] += 1
    grouped = {key: {value: dict(correct=c, total=n, accuracy_percent=100*c/n)
        for value, (c,n) in sorted(groups.items())} for key, groups in metrics.items()}
    return predictions, dict(status='PASS', policy=POLICY, official_mmau_pro_score=False,
        total=count, correct=correct, accuracy_percent=100*correct/count, groups=grouped,
        empty_answers=sum(x['empty_answer'] for x in predictions),
        max_new_tokens_stops=sum(x['stop_reason']=='max_new_tokens' for x in predictions),
        predictions_sha256=common.sha(predictions))


def run(directory, catalog, rows):
    predictions, result = calculate(catalog, rows)
    common.write_json(directory/'predictions_textmatch.json', predictions)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=['row_index','source_row_index','id','category','answer','model_output','correct','audio_count','length_type','choices_count','empty_answer','stop_reason'])
    writer.writeheader()
    writer.writerows({k:p[k] for k in writer.fieldnames} for p in predictions)
    (directory/'predictions_textmatch.csv').write_text(buffer.getvalue(),encoding='utf-8',newline='')
    common.write_json(directory/'scoring_report.json', result)
    return result


def read_completed(directory):
    """Read-only, no journal repair; identity checks also guard cross-model mixes."""
    from . import arguments, storage
    config = json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    catalog = json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
    model = config.get('model')
    if model not in registry.MODELS:
        raise ValueError('unknown model identity')
    spec, restored = registry.MODELS[model], config.get('s2_restore', {})
    if (config.get('benchmark') != registry.BENCHMARK or config.get('model_run') != spec['run']
            or config.get('checkpoint_step') != registry.STEP or config.get('protocol') != arguments.protocol()
            or config.get('manifest_seal_sha256') != registry.EXPECTED_SEAL
            or restored.get('schema_version') != spec['schema'] or restored.get('route') != spec['route']
            or restored.get('stage') != spec['stage'] or restored.get('step') != registry.STEP or restored.get('cursor') != [2, 0]
            or common.sha(catalog) != config.get('input_catalog_sha256')):
        raise ValueError('saved model/run/Stage2/manifest/protocol/catalog identity differs')
    initialization = restored.get('initialization_recorded', {})
    if (restored.get('initialization_kind') != 'published_model_only_skip_project_stage1'
            or initialization.get('sha256') != registry.PUBLISHED_SHA256
            or type(initialization.get('bytes')) is not int or initialization['bytes'] <= 0
            or 'stage1_initialization_recorded' in restored or 'base_initialization_recorded' in restored):
        raise ValueError('saved schema457 direct published initialization identity differs')
    rows = []
    with (directory/'raw_generations.jsonl').open('rb') as stream:
        for raw in stream:
            if not raw.endswith(b'\n'):
                raise ValueError('incomplete raw generation; resume worker before scoring')
            rows.append(json.loads(raw))
    # All numeric decisions are rederived, never trusted from an old report.
    predictions, result = calculate(catalog, rows)
    prompts = [dict(id=s['id'],prompt_normalized=r['generation']['prompt_normalized'],
                    prompt_token_ids=r['generation']['prompt_token_ids']) for s,r in zip(catalog,rows)]
    if common.sha(prompts) != config.get('native_prompt_sha256'):
        raise ValueError('saved prompt tokens differ from CPU admission')
    anchors = {0}
    for n in (2,3):
        first = next((i for i,s in enumerate(catalog) if len(s['audio_paths']) == n), None)
        if first is not None:
            anchors.add(first)
    for index in anchors:
        g = rows[index]['generation']
        if (g.get('full_prefix_reference', {}).get('status') != 'PASS'
                or not all(g.get('native_repeat_parity', {}).get(k) is True
                           for k in ('generated_token_ids','generated_text','prompt_token_ids','prefix'))):
            raise ValueError('missing single/multi-audio reference/parity anchor')
    return config, catalog, rows, predictions, result
