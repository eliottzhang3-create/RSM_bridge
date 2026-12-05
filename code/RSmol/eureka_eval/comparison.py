"""Compare original benchmark content, with model-native differences explicit."""
import json
from eureka_audio import common
from . import prompt

def check(args, catalog):
    differences = dict(precision='Eureka BF16 vs reference FP32', attention='Eureka SDPA',
                       audio='Eureka full recording and native mel/chunking',
                       template='Eureka chat template and tokenizer', repetition_penalty=1.05,
                       answer_instruction=prompt.INSTRUCTION,
                       generation_budget='same numeric limit only when reference uses100; tokenizer units differ')
    if args.reference_root is None:
        return dict(status='NOT_REQUESTED', known_protocol_differences=differences,
                    official_metadata_and_scorer_audit='independently_required')
    folder = args.reference_root/args.benchmark
    paths = [folder/n for n in ('run_config.json', 'input_catalog.json', 'evaluation_report.json')]
    config, original, report = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    if (report.get('status') != 'PASS' or report.get('rows_completed') != 1000
            or report.get('official_evaluation', {}).get('reported_rows') != 1000
            or report.get('official_evaluation', {}).get('status') != 'PASS'
            or config.get('protocol', {}).get('dtype') != 'float32'
            or config.get('metadata_sha256') != common.file_sha(args.metadata_json)
            or config.get('scorer_sha256') != common.file_sha(args.evaluation_script)
            or len(original) != 1000 or len(catalog) != 1000):
        raise ValueError('reference must be successful same-metadata/scorer full1000 FP32 evaluation')
    fields = ('id', 'row_index', 'question', 'choices', 'answer', 'official_record', 'audio_source_sha256')
    for i, (before, after) in enumerate(zip(original, catalog)):
        changed = [f for f in fields if before.get(f) != after.get(f)]
        base=after.get('benchmark_prompt')
        if base!=before.get('prompt') or not isinstance(base,str) or after.get('prompt')!=prompt.build(base):
            changed.append('question_options_prompt_or_answer_instruction')
        if changed:
            raise ValueError(f'cross-model original input differs at {i}: {changed}')
    return dict(status='PASS', source_content_equal=True, rows=1000,
                original_question_options_prompt_equal=True,
                reference_files={p.name: common.file_sha(p) for p in paths},
                reference_protocol=config['protocol'], known_protocol_differences=differences,
                evaluation_settings_equal_except_model=False)
