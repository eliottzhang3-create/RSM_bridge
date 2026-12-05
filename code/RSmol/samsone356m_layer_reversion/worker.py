"""Independent per-GPU conditions; bind the inherited card before importing Torch."""
import json
import os
import sys
import traceback
from samsone_stage1 import common
from . import arguments, config


def binding(env):
    rank, local, world, local_world = (int(env[k]) for k in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE'))
    devices = [v.strip() for v in env.get('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(4)))).split(',')]
    if (world != 4 or local_world != 4 or rank != local or not 0 <= rank < 4 or len(devices) != 4 or
            len(set(devices)) != 4 or any(not v or v == '-1' for v in devices)):
        raise ValueError('four distinct scheduler-visible GPUs and four local workers required')
    return rank, devices[rank]


def run_conditions(a, rank, instance, model, bank, prepared, expected):
    from . import benchmark
    result = []
    for condition in config.conditions(a.target)[rank::config.WORLD]:
        report = benchmark.run(a, condition, instance, model, bank, prepared, expected)
        result.append(dict(condition=condition['id'], status=report['status']))
        if report['status'] != 'PASS':
            raise RuntimeError(f'condition failed: {condition["id"]}; see its evaluation_report.json')
    return result


def main(argv=None):
    if 'torch' in sys.modules:
        raise RuntimeError('GPU binding must precede Torch import')
    rank, device = binding(os.environ)
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    a = arguments.parse(argv)
    folder = a.output_dir/'ranks'/f'rank{rank:02d}'
    report = dict(status='RUNNING', rank=rank, visible_device=device)
    try:
        import torch
        from . import admission, runtime
        expected = json.loads((a.output_dir/'run_config.json').read_text(encoding='utf-8'))
        common.write_json(folder/'worker_report.json', report)
        if torch.cuda.device_count() != 1:
            raise ValueError('worker must see exactly one GPU')
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        prepared = admission.prepare(a)
        instance, model, bank = runtime.construct(a, device='cuda:0')
        actual = admission.identity(a, model, prepared)
        try:
            admission.verify_identity(expected, actual)
        except admission.IdentityMismatch as exc:
            report['identity_mismatches'] = exc.differences
            report['identity_actual'] = str(folder/'identity_actual.json')
            common.write_json(folder/'identity_actual.json', actual)
            raise
        report['conditions'] = run_conditions(a, rank, instance, model, bank, prepared, expected)
        if arguments.source_identity() != expected['source_sha256']:
            raise ValueError('source changed during experiment')
        if common.file_sha(a.metadata_json) != expected['metadata_sha256']:
            raise ValueError('metadata changed during experiment')
        report.update(status='PASS', gpu_uuid=uuid, experiment_sha256=common.sha(expected))
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
    common.write_json(folder/'worker_report.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
