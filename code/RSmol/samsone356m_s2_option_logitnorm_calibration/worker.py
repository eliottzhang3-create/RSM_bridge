"""Bind scheduler GPU before Torch import. One transaction per fixed sampled question."""
import json
import os
import sys
import time
import traceback
from . import arguments, contract, inputs, io


def device_binding(env):
    if any(int(env.get(k, '1')) != 1 for k in ('WORLD_SIZE', 'LOCAL_WORLD_SIZE')) or any(int(env.get(k, '0')) != 0 for k in ('RANK', 'LOCAL_RANK')):
        raise ValueError('single-process, single-GPU calibration required')
    devices = [v.strip() for v in env.get('CUDA_VISIBLE_DEVICES', '0').split(',')]
    if len(devices) != 1 or not devices[0] or devices[0] == '-1':
        raise ValueError('exactly one scheduler-visible GPU required')
    return devices[0]


def run_samples(a, engine, manifest, binding):
    from . import statistics, storage
    journal = storage.Journal(a.output_dir, manifest['records'], io.digest(binding))
    reused = len(journal.rows)
    for record in manifest['records'][reused:]:
        started = time.monotonic()
        value = engine.prefix(record)
        z, audit = engine.extract(value, record, controls=record['row_index'] < 12)
        exits = {name: statistics.actual(z[t], record) for t, name in enumerate(contract.EXITS)}
        journal.append(record, z, exits, audit)
        del value, z
        print(json.dumps(dict(event='CALIBRATION_SAMPLE_DONE', completed=len(journal.rows),
            samples=contract.SAMPLES, sample_key=record['sample_key'], source_row_index=record['source_row_index'],
            seconds=time.monotonic()-started)), flush=True)
    if len(journal.rows) != contract.SAMPLES:
        raise ValueError('incomplete fixed1000 sample')
    new = contract.SAMPLES-reused
    return dict(rows=contract.SAMPLES, exits=3*contract.SAMPLES, reused_questions=reused,
        new_questions=new, new_audio_encodes=new, new_formal_block_calls=70*new,
        questions_sha256=io.file_sha(journal.path), progress_sha256=io.file_sha(journal.progress),
        artifact_inventory_sha256=io.digest([r['artifact'] for r in journal.rows]),
        scientific_status='READY' if all(r['audit']['scientific_status'] == 'READY' for r in journal.rows) else 'REVIEW_REQUIRED')


def main(argv=None):
    if 'torch' in sys.modules:
        raise RuntimeError('worker must bind its GPU before importing Torch')
    device = device_binding(os.environ)
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    launch = arguments.parse(argv, 'worker')
    config = io.verify_seal(io.read(launch.config))
    a = arguments.from_config(config)
    report = dict(status='RUNNING', phase=1, visible_device=device)
    owned = False
    try:
        import torch
        from samsone_stage1 import environment
        from . import admission, runtime
        torch.set_num_threads(1)
        torch.manual_seed(contract.SEED)
        torch.cuda.manual_seed_all(contract.SEED)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        with io.lock(a.output_dir, '.worker.lock'):
            admission.compare(config['binding'], io.read(a.output_dir/'run_config.json'))
            owned = True
            manifest = inputs.verify(io.read(a.output_dir/'input_manifest.json'))
            if manifest != config['input_manifest']:
                raise ValueError('worker sample differs from admitted sample')
            inputs.verify_sources(manifest)
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise ValueError('one allocated CUDA device required')
            report['gpu_uuid'] = str(torch.cuda.get_device_properties(0).uuid)
            env = environment.check()
            if env['status'] != 'ENVIRONMENT_READY':
                raise ValueError('worker existing environment failed')
            print(json.dumps(dict(event='CALIBRATION_GPU_LOAD', initialization='released_plus_fresh_gate')), flush=True)
            engine, model = runtime.construct(a, 'cuda:0')
            admission.compare(config['binding'], admission.identity(manifest, model, env, a))
            # Full sampled BPE/first-letter validation was repeated on the CPU node.
            io.write(a.output_dir/'model_audit.json', model)
            report.update(run_samples(a, engine, manifest, config['binding']))
            engine.verify()
            if runtime.state_digest(engine.instance.model) != model['state_sha256']:
                raise ValueError('model values changed during no-gradient calibration')
            inputs.verify_sources(manifest)
            if contract.source_identity() != config['binding']['source_sha256']:
                raise ValueError('source changed during extraction')
            report.update(status='PASS', state_unchanged=True, experiment_sha256=io.digest(config['binding']),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0), radius_selected=False)
            io.write(a.output_dir/'worker_report.json', report)
            io.write(a.output_dir/'raw_complete.json', dict(status='PASS', rows=contract.SAMPLES,
                exits=3*contract.SAMPLES, experiment_sha256=io.digest(config['binding']),
                questions_sha256=report['questions_sha256'], progress_sha256=report['progress_sha256'],
                artifact_inventory_sha256=report['artifact_inventory_sha256']))
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        path = a.output_dir/'worker_report.json' if owned else a.output_dir.parent/(a.output_dir.name+f'.worker-failure-{time.time_ns()}.json')
        io.write(path, report)
    print(json.dumps(report, allow_nan=False), flush=True)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
