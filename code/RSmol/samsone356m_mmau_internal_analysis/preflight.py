"""Exact inherited checkpoint contracts, full benchmark/text and donor admission."""
import importlib
import json
import traceback
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.preflight import asset_identity
from samsone356m_internal_common import configuration
from . import config, data


def admission(config, a, device='cpu'):
    from samsone_stage1 import environment
    source = config.source_identity()
    env = environment.check()
    if env['status'] != 'ENVIRONMENT_READY':
        raise RuntimeError('existing offline environment failed: '+repr(env))
    rows, dataset_audit = data.catalog(a)
    plan = data.prepare_plan(a, rows)
    runtime = importlib.import_module(config.MODELS[a.variant]['runtime'])
    instance, model_audit = runtime.construct(a, device=device, dtype='float32')
    descriptions = [data.describe(instance, row) for row in rows]
    queries, views = [], []
    for row, d in zip(rows, descriptions):
        if config.BENCHMARK == 'mmar':
            family = config.MODELS[a.variant]['runtime'].removesuffix('.runtime')
            q = importlib.import_module(family+'.query').describe(instance, row)
            if len(q['option_ids']) != len(d['token_ids']):
                raise ValueError('CA query/prompt token alignment differs')
            queries.append(q)
            views.append(dict(row_index=row['row_index'], shift=0, description=common.sha(d), query=common.sha(q)))
        else:
            for shift, order, view in data.rotations(row):
                desc = d if shift == 0 else data.describe(instance, view)
                views.append(dict(row_index=row['row_index'], shift=shift, order=order, description=common.sha(desc)))
    bindings = dict(catalog=common.sha(rows), prompts=common.sha(descriptions), views=common.sha(views),
                    audio_plan=common.sha(plan), checkpoint=model_audit['checkpoint_sha256'],
                    assets=asset_identity(model_audit), source=source)
    for key, actual in bindings.items():
        expected = getattr(a, 'expected_'+key+'_sha256', None)
        if expected is not None and expected != actual:
            raise ValueError('sealed admission changed: '+key)
    report = dict(status='READY_FOR_GPU', task=a.task, variant=a.variant, bindings=bindings,
                  model=model_audit, dataset_audit=dataset_audit, environment=env,
                  expected_decisions=sum(len(config.inventory(a.task, r)) for r in rows),
                  training_dataset_seal=model_audit.get('s2_restore', {}).get('training_dataset_seal_recorded'))
    return instance, rows, descriptions, queries, views, plan, report


def _main(config, argv=None):
    a = config.resolve(config.parser().parse_args(argv))
    common.offline()
    if a.check_args:
        print(json.dumps(dict(status='PREVIEW_ONLY', task=a.task, checkpoint=str(a.checkpoint), protocol=config.protocol())))
        return 0
    try:
        import torch
        torch.set_num_threads(1)
        instance, _, _, _, _, plan, report = admission(config, a)
        report['prepared_audio_plan'] = plan
        del instance
    except Exception as exc:
        report = dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
    if a.report:
        common.write_json(a.report, report)
    print(json.dumps(dict(status=report['status'], task=a.task, report=str(a.report), error=report.get('error'))), flush=True)
    return int(report['status'] != 'READY_FOR_GPU')


def main(argv=None):
    return _main(config, argv)


if __name__ == "__main__":
    raise SystemExit(main())
