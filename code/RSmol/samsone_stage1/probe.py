"""Small real-GPU inference probe; no benchmark scoring or training."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import traceback

from . import common, dataset, environment


def parse_args(argv=None):
    p = common.parser(__doc__)
    common.add_probe_args(p)
    args = p.parse_args(argv)
    try:
        return common.resolve(args)
    except ValueError as exc:
        p.error(str(exc))


def read_journal(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        # Stage one is tiny: preserve evidence and reject incomplete writes.
        raise ValueError('unfinished samples.jsonl tail; preserve it and choose a new output directory')
    rows = [json.loads(line) for line in data.splitlines()]
    for i, row in enumerate(rows):
        if row['row_index'] != i or row.get('status') != 'generated' or not isinstance(row.get('generated_token_ids'), list):
            raise ValueError('invalid complete stage-one journal record')
        expected_sha = common.sha({k: v for k, v in row.items() if k != 'record_sha256'})
        if row.get('record_sha256') != expected_sha:
            raise ValueError('stage-one journal record was modified')
    return rows


def execute(args):
    started = time.monotonic()
    report = dict(status='FAILED', protocol=common.protocol(args.dtype),
                  benchmark=args.benchmark, expected_samples=args.samples,
                  official_scoring='NOT_RUN', training='NOT_RUN', rows_completed=0)
    claimed = False
    phase = 'environment'
    try:
        report['environment'] = environment.check()
        if report['environment']['status'] != 'ENVIRONMENT_READY':
            raise RuntimeError('existing environment failed functional checks; see environment report')
        phase = 'select_first_rows'
        samples = dataset.select(args)
        from . import runtime
        phase = 'load_model'
        model, model_audit = runtime.construct(args, device='cuda:0', dtype=args.dtype)
        report['model_audit'] = model_audit
        identity = dict(protocol=common.protocol(args.dtype), checkpoint_sha256=model_audit['checkpoint_sha256'],
                        source_sha256=common.source_identity(), metadata_sha256=common.file_sha(args.metadata_json),
                        selected_inputs_sha256=dataset.identity(samples), benchmark=args.benchmark, samples=args.samples,
                        tokenizer=model_audit['tokenizer'], whisper_config=model_audit['whisper_config'],
                        text_config=model_audit.get('text_config'),
                        feature_extractor_config=model_audit.get('feature_extractor_config'),
                        environment_versions={c['component']: c.get('version') for c in report['environment']['checks']})
        from mizar_s1_ced_reasonaqa5000_eval.storage import claim_output
        claim_output(args.output_dir, identity)
        claimed = True
        report['run_identity'] = identity
        journal = args.output_dir/'samples.jsonl'
        completed = read_journal(journal)
        if len(completed) > len(samples):
            raise ValueError('journal contains more rows than the requested sample count')
        for row, sample in zip(completed, samples):
            if (row['id'], row['prompt'], row['audio_source_sha256']) != (sample['id'], sample['prompt'], sample['audio_source_sha256']):
                raise ValueError('completed sample identity disagrees with source')
        report['rows_reused'] = len(completed)
        phase = 'native_generation'
        for sample in samples[len(completed):]:
            with dataset.paths(sample) as audio_paths:
                result = runtime.generate(model, audio_paths, sample['prompt'])
                if sample['row_index'] == 0:
                    reference = runtime.generate(model, audio_paths, sample['prompt'], observers=False)
                    keys = ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix')
                    if any(result[k] != reference[k] for k in keys):
                        raise ValueError('observed adapter differs from native public inference')
                    result['native_repeat_parity'] = {key: True for key in keys}
                    result['native_reference_seconds'] = reference['generation_seconds']
            row = {key: value for key, value in sample.items() if key != 'audio'}
            row.update(status='generated', **result)
            row['record_sha256'] = common.sha(row)
            with journal.open('a', encoding='utf-8', newline='\n') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            completed.append(row)
            report['rows_completed'] = len(completed)
            print(json.dumps(dict(event='SAMPLE_DONE', benchmark=args.benchmark, row_index=row['row_index'],
                                  id=row['id'], generated_text=row['generated_text'], stop_reason=row['stop_reason']),
                             ensure_ascii=False), flush=True)
        phase = 'finalize'
        if len(completed) != args.samples or not completed[0].get('native_repeat_parity'):
            raise ValueError('stage-one sample coverage/native parity is incomplete')
        report.update(status='INFERENCE_ONLY_PASS', rows_completed=len(completed),
                      empty_answers=sum(not row['generated_text'] for row in completed),
                      eos_stops=sum(row['stop_reason'] == 'eos_token' for row in completed),
                      quality='Review samples.jsonl; this verifies execution, not answer accuracy.')
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), failed_phase=phase)
    report['elapsed_seconds'] = time.monotonic()-started
    if claimed:
        report_path = args.output_dir/'inference_report.json'
    else:
        report_path = args.output_dir.parent/(args.output_dir.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')
    common.write_json(report_path, report)
    report['report_path'] = str(report_path)
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.check_args:
        print(json.dumps(dict(binding=common.printable(args), protocol=common.protocol(args.dtype))))
        return 0
    from mizar_s1_ced_reasonaqa5000_eval.storage import output_lock
    with output_lock(args.output_dir):
        report = execute(args)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report['status'] != 'INFERENCE_ONLY_PASS')


if __name__ == '__main__':
    raise SystemExit(main())
