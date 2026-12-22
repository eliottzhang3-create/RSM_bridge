"""Four-task per-model generation, durable resume and existing CPU scoring."""
import json
import os
import time
import traceback
from samsone_stage1 import common, environment
from . import arguments, data, registry, runtime, scoring, storage

PARITY_KEYS = ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix')


def identity(a, model, audit, text, env):
    value = dict(benchmark=a.benchmark, model=a.model, model_run=registry.MODELS[a.model]['run'], checkpoint_step=a.step,
        protocol=arguments.protocol(a.benchmark), checkpoint_sha256=model['checkpoint_sha256'], source_sha256=arguments.source_identity(),
        s2_restore=model['s2_restore'], input_catalog_sha256=audit['catalog_sha256'],
        native_prompt_sha256=text['native_prompt_sha256'], **audit['assets'],
        tokenizer=model['tokenizer'], text_config=model['text_config'], whisper_config=model['whisper_config'],
        feature_extractor_config=model.get('feature_extractor_config'),
        environment_versions={c['component']: dict(version=c.get('version'), libsndfile=c.get('libsndfile_version'))
                              for c in env.get('checks', [])}, torch_cuda_build=env.get('torch_cuda_build'))
    if a.benchmark=='adqa':value['adqa_partition_sha256']=audit['adqa_partition']['seal_sha256']
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def binding_check(a, name, actual):
    expected = getattr(a, 'expected_'+name+'_sha256')
    if expected is not None and actual != expected:
        raise ValueError(f'{name} changed since CPU submission admission: expected={expected}, actual={actual}')


def failure_path(a):
    # Include MODEL even for a failed attempt pointed at the other model's directory.
    return a.output_dir.parent/(a.output_dir.name+f'.{a.model}.failure-{os.getpid()}-{time.time_ns()}.json')


def anchors(catalog):
    result = {0}
    for count in (2,3):
        index = next((i for i,s in enumerate(catalog) if len(s.get('audio_paths',[None])) == count), None)
        if index is not None:
            result.add(index)
    return result


def execute(a):
    start, claimed, journal, phase = time.monotonic(), False, None, 'gpu_environment'
    count = registry.ROWS[a.benchmark]
    report = dict(status='FAILED', model=a.model, model_run=registry.MODELS[a.model]['run'],
        benchmark=a.benchmark, checkpoint_step=a.step, expected_rows=count, rows_completed=0, rows_reused=0,
        protocol=arguments.protocol(a.benchmark), official_mmau_pro_score=False, scoring={'status':'NOT_RUN'})
    try:
        report['gpu_binding'] = runtime.validate_gpu()
        arguments.verify_parents()
        phase = 'environment'
        env = environment.check(); report['environment'] = env
        if env['status'] != 'ENVIRONMENT_READY':
            raise RuntimeError('existing environment failed functional checks')
        phase = 'validate_complete_dataset'
        records, audit, catalog = data.prepare(a); report['dataset_audit'] = audit
        binding_check(a, 'catalog', audit['catalog_sha256'])
        binding_check(a, 'assets', audit['assets_sha256'])
        phase = 'load_model'
        instance, model = runtime.construct(a, device='cuda:0', dtype='float32'); report['model_audit'] = model
        data.verify_model_binding(a,model,audit)
        binding_check(a, 'checkpoint', model['checkpoint_sha256'])
        binding_check(a, 'source', arguments.source_identity())
        phase = 'validate_native_text'
        text = runtime.audit_inputs(instance, a, catalog); report['text_audit'] = text
        binding_check(a, 'native_prompt', text['native_prompt_sha256'])
        phase = 'claim_output'
        binding = identity(a, model, audit, text, env)
        storage.claim_output(a.output_dir, binding); claimed = True
        common.write_json(a.output_dir/'input_catalog.json', catalog)
        if a.benchmark=='adqa':data.adqa_partition.install(a.output_dir,audit['adqa_partition'])
        phase = 'resume_journal'
        journal = storage.Journal(a.output_dir, catalog)
        report['rows_reused'] = report['rows_completed'] = len(journal.rows)
        reference_indices = anchors(catalog)
        phase = 'inference'
        for traversed, sample in enumerate(data.iterate(a,records,catalog),1):
            index=sample['row_index']
            described=data.describe(a,sample)
            if described!=catalog[index]:raise ValueError('input changed since catalog admission')
            if index < report['rows_reused']:
                continue
            report['active_row'] = dict(row_index=index, id=sample['id'], audio_paths=sample.get('audio_paths',[sample.get('audio_path')]))
            with data.paths(a, sample) as paths:
                generation = runtime.generate(instance, paths, sample['prompt'], verify_reference=index in reference_indices)
                if index in reference_indices:
                    plain = runtime.generate(instance, paths, sample['prompt'], observers=False)
                    if any(generation[k] != plain[k] for k in PARITY_KEYS):
                        raise ValueError('observed/public native single-or-multi-audio generation differs')
                    generation['native_repeat_parity'] = dict.fromkeys(PARITY_KEYS, True)
            journal.append(described, generation); report['rows_completed'] = len(journal.rows)
            if index == 0 or (index+1) % 10 == 0:
                print(json.dumps(dict(event='EVALUATION_PROGRESS', model=a.model, rows_completed=len(journal.rows),
                    expected_rows=count, id=sample['id'], text=generation['generated_text']), ensure_ascii=False), flush=True)
        phase = 'coverage'
        if traversed!=count or len(journal.rows) != count:
            raise ValueError('complete benchmark coverage required; no skips')
        for index in reference_indices:
            g = journal.rows[index]['generation']
            if (g.get('full_prefix_reference', {}).get('status') != 'PASS'
                    or not all(g.get('native_repeat_parity', {}).get(k) is True for k in PARITY_KEYS)):
                raise ValueError('single/multi-audio reference/parity anchor missing')
        if data.assets(a) != audit['assets'] or arguments.source_identity() != binding['source_sha256']:
            raise ValueError('source metadata/scorer/implementation changed during generation')
        report['inference_coverage'] = dict(status='PASS', rows=count, skipped=0, reference_anchor_indices=sorted(reference_indices))
        phase = 'scoring'
        result = data.score(a, records, catalog, journal.rows); report['scoring'] = result
        report['official_evaluation']=result if a.benchmark in ('mmau','mmar') else None
        if a.benchmark=='adqa':report['primary_metric']=result['adqa_partition']['groups'][data.adqa_partition.NONSELECTED]
        if result['status'] != 'PASS':
            raise RuntimeError('transferred scoring failed')
        report.update(status='PASS', active_row=None)
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), failed_phase=phase)
        if isinstance(exc,data.ADMISSION_ERRORS):
            report.update(admission_phase=exc.phase, admission_errors=exc.errors)
        if journal is not None:
            report['rows_completed'] = len(journal.rows)
    report['elapsed_seconds'] = time.monotonic()-start
    path = a.output_dir/'evaluation_report.json' if claimed else failure_path(a)
    common.write_json(path, report)
    return dict(report, report_path=str(path))


def run(a):
    try:
        with storage.output_lock(a.output_dir):
            return execute(a)
    except Exception as exc:
        report = dict(status='FAILED', model=a.model, benchmark=a.benchmark,
            failed_phase='output_lock_or_report', error=repr(exc), traceback=traceback.format_exc())
        path = failure_path(a); common.write_json(path, report)
        return dict(report, report_path=str(path))


def main(argv=None):
    a = arguments.parse(argv)
    if a.check_args:
        print(json.dumps(dict(binding=common.printable(a), protocol=arguments.protocol(a.benchmark))))
        return 0
    runtime.bind_gpu_environment()
    report = run(a); print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
