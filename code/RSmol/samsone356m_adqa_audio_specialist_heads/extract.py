"""Single-process GPU extraction; resume only missing complete audio/silence pairs."""
import json
import time
import traceback
from samsone_stage1 import common
from . import arguments, config, storage, prepare, admission


def gpu():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('scheduler must expose exactly one CUDA GPU')
    torch.cuda.set_device(0)
    if not torch.cuda.is_bf16_supported():
        raise ValueError('GPU does not support BF16')
    p = torch.cuda.get_device_properties(0)
    if '3090' not in p.name:
        raise ValueError('expected scheduled RTX3090, got '+p.name)
    return dict(name=p.name, uuid=str(getattr(p, 'uuid', 'unavailable')), memory=p.total_memory)


def run(a):
    report = dict(status='FAILED', rows_completed=0, protocol=config.protocol())
    with storage.lock(a.output_dir):
        try:
            device = gpu()
            env = admission.check_environment()
            manifest = prepare.ensure(a)
            admission.log('gpu_model_load_start')
            from .runtime import construct
            runtime, model = construct(a, 'cuda:0')
            binding = admission.identity(manifest, model, env)
            storage.claim(a.output_dir, binding)
            storage.freeze(a.output_dir/'input_manifest.json', manifest)
            journal = storage.Journal(a.output_dir, manifest, binding)
            report.update(rows_expected=len(manifest['records']), rows_completed=len(journal.rows),
                          model_audit=model, gpu=device, split=manifest['split'],
                          run_sha256=common.sha(binding), resumed_pairs=len(journal.rows))
            admission.log('gpu_ready', completed=len(journal.rows), total=len(manifest['records']))
            controls_done = False
            for r in manifest['records'][len(journal.rows):]:
                started = time.monotonic()
                admission.log('item_start', index=r['index'], id=r['id'])
                resident_record = prepare.runtime_record(a, r)
                clean = runtime.prefix(resident_record)
                if not controls_done:
                    diagnostics = runtime.controls(clean)
                    common.write_json(a.output_dir/'controls.json', dict(id=r['id'], diagnostics=diagnostics))
                    admission.log('numeric_diagnostics', **diagnostics)
                    controls_done = True
                audio = runtime.measure(r, clean)
                silent = runtime.prefix(resident_record, silence=True)
                silence = runtime.measure(r, silent)
                if clean['waveform'] != silent['waveform']:
                    raise ValueError('matched silence waveform metadata changed')
                import torch
                if (not torch.equal(clean['mask'], silent['mask'])
                        or not torch.equal(clean['prefix'][:, 52:], silent['prefix'][:, 52:])):
                    raise ValueError('audio/silence text or sequence mask differs')
                journal.add(audio, silence)
                report['rows_completed'] = len(journal.rows)
                admission.log('item_done', completed=len(journal.rows), seconds=time.monotonic()-started)
                del clean, silent
            import torch
            report.update(status='EXTRACTION_PASS', peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                          scientific_conclusion='PENDING_INDEPENDENT_ANALYSIS')
            common.write_json(a.output_dir/'extraction_report.json', report)
        except Exception as exc:
            report.update(error=repr(exc), traceback=traceback.format_exc())
            # Never overwrite a different run's report on an ownership failure.
            if (a.output_dir/'run_config.json').exists() and report.get('run_sha256'):
                common.write_json(a.output_dir/'extraction_report.json', report)
            raise
    from .analyze import run as analyze
    summary = analyze(a)
    print(json.dumps(dict(status='COMPLETE', extraction=report['status'], analysis=summary), ensure_ascii=False))
    return 0


def main(argv=None):
    return run(arguments.parse(argv))


if __name__ == '__main__':
    raise SystemExit(main())
