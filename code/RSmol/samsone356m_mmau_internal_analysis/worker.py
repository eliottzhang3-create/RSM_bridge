"""One allocated3090 per task; shared first states and durable per-question commits."""
import argparse
import importlib
import json
import platform
import time
import traceback
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.frontend import bind_gpu_environment, gpu, model_digest, tensor_sha
from . import storage, reuse
from . import config, data, preflight


def run(config, a, gpu_audit, device='cuda:0'):
    import torch
    from .frontend import Frontend
    instance, rows, descriptions, queries, view_plan, plan, admitted = preflight.admission(config, a, device)
    ca = config.BENCHMARK == 'mmar'
    frontend = Frontend(instance, a.output_root, admitted['bindings']['source'], ca=ca)
    engine = importlib.import_module(config.NAME+'.engine').Engine(instance, a.variant)
    identity = json.loads(json.dumps(dict(schema=1, task=a.task, model_spec=config.MODELS[a.variant],
        bindings=admitted['bindings'], protocol=config.protocol(), execution=dict(torch=str(torch.__version__),
            transformers=__import__('transformers').__version__, python=platform.python_version(), lm_device=device,
            frontend_device='cpu', threads=torch.get_num_threads(), gpu_name=gpu_audit['name'],
            torch_cuda=torch.version.cuda, smoke_rows=a.smoke_rows))))
    directory = a.output_dir
    started = time.monotonic()
    importer = reuse.Importer(config, a, rows, admitted, identity['execution'])
    with storage.output_lock(directory):
        storage.claim_output(directory, identity)
        for name, value in [('input_catalog.json', rows), ('prompts.json', descriptions), ('query_plan.json', queries),
                            ('view_plan.json', view_plan), ('audio_plan.json', plan)]:
            storage.immutable_json(directory/name, value)
        common.write_json(directory/'model_audit.json', admitted)
        journal = storage.Journal(config, directory, rows, a.task)
        path = directory/'analysis_report.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8')).get('status') in ('PASS', 'SMOKE_PASS'):
            if not a.smoke_rows:
                storage.complete(config, directory, a.task)
            print(json.dumps(dict(status='SMOKE_PASS_REUSED' if a.smoke_rows else 'PASS_REUSED', task=a.task)), flush=True)
            return
        limit = a.smoke_rows or len(rows)
        report = dict(status='RUNNING', task=a.task, identity_sha256=common.sha(identity), rows_completed=len(journal.rows),
                      expected_decisions=sum(len(config.inventory(a.task, r)) for r in rows[:limit]), gpu=gpu_audit,
                      requested_rows=limit, smoke_only=bool(a.smoke_rows),
                      full_hidden_states_returned=False, prefix_cache_returned=False)
        report.update(reuse_source_status=importer.reason, legacy_rows_available=len(importer.items),
                      reused_rows=sum('reuse_provenance' in q for q in journal.rows),
                      audio_length_mismatches=[dict(row_index=q['row_index'], input_row=q['input_provenance']['input_row'],
                          **q['input_provenance']['audio_length']) for q in journal.rows
                          if q['input_provenance'].get('audio_length', {}).get('difference_samples', 0) != 0])
        common.write_json(path, report)
        before = model_digest(instance.model)
        verified = {}

        def encode(index, silence=False):
            meta = plan[index]
            actual = data.audio_path(a, rows[index])
            stat = actual.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            if index not in verified:
                if stat.st_size != meta['encoded_bytes'] or common.file_sha(actual) != meta['encoded_sha256']:
                    raise ValueError('audio changed since admission')
                verified[index] = stamp
            elif verified[index] != stamp:
                raise ValueError('audio changed during task')
            value, context, audit = frontend.audio(actual, meta, silence)
            end = actual.stat()
            if (end.st_size, end.st_mtime_ns) != stamp:
                raise ValueError('audio changed during frontend')
            return value, context, dict(audit, audio_relative=meta['audio_relative'], encoded_sha256=meta['encoded_sha256'],
                audio_source_kind=rows[index].get('audio_source_kind', 'file'),
                audio_path_scope=rows[index].get('audio_path_scope', 'audio_root'),
                source_group=meta['source_group'], source_fold=meta['source_fold'],
                dependency_component=meta.get('dependency_component'), input_row=index)

        try:
            first = len(journal.rows)
            for i in range(first, limit):
                row = rows[i]
                index = plan[i]['donor_row'] if a.audio == 'donor' else i
                projected, context, provenance = encode(index, a.audio == 'silence')
                provenance.update(target_row=i, donor_row=index if a.audio == 'donor' else None,
                    donor_id=rows[index]['id'] if a.audio == 'donor' else None,
                    target_source_fold=plan[i]['source_fold'], duration_relative_error=plan[i]['duration_relative_error'] if a.audio == 'donor' else 0)
                provenance['duration_matching_policy'] = 'original_header_estimate_pairing_retained_no_repairing'
                decisions, views, artifacts = {}, {}, []
                if provenance['audio_length']['difference_samples'] != 0:
                    report['audio_length_mismatches'].append(dict(row_index=i, input_row=index, **provenance['audio_length']))
                if i < len(importer.items):
                    prefix_hashes = {}
                    for shift, order, view in data.rotations(row):
                        d = descriptions[i] if shift == 0 else data.describe(instance, view)
                        prefix, mask = frontend.prefix(projected, d)
                        prefix_hashes[f'r{shift:02d}'] = tensor_sha(prefix)
                    okay, reuse_reason = importer.eligible(i, provenance, prefix_hashes)
                    if okay:
                        journal.append(importer.copy(i, provenance, directory))
                        report.update(rows_completed=i+1, reused_rows=report['reused_rows']+1,
                                      seconds=time.monotonic()-started)
                        common.write_json(path, report)
                        print(json.dumps(dict(task=a.task, rows=i+1, total=limit, action='REUSED_VERIFIED',
                                              no_transformer_blocks_executed=True)), flush=True)
                        continue
                    print(json.dumps(dict(task=a.task, row=i, action='RECOMPUTE_INPUT_CHANGED', reason=reuse_reason)), flush=True)
                verify = i in (0, 1, 2, len(rows)-1, first)
                if ca:
                    donor_index = plan[i]['donor_row']
                    _, donor_context, donor_audit = encode(donor_index)
                    provenance['CA_donor'] = dict(donor_audit, donor_row=donor_index, donor_id=rows[donor_index]['id'],
                        duration_relative_error=plan[i]['duration_relative_error'], native50_replaced=False)
                    d = descriptions[i]
                    prefix, mask = frontend.prefix(projected, d)
                    result, audit, arrays = engine.collect(prefix, mask, row, d, context, donor_context, queries[i], verify)
                    decisions = {'r00/'+k: v for k, v in result.items()}
                    views['r00'] = dict(order=list(range(len(row['choices']))), prefix_sha256=tensor_sha(prefix),
                        description_sha256=common.sha(d), query_sha256=queries[i]['sha256'], audit=audit)
                    artifacts.append(storage.save_arrays(directory, f'router_data/row_{i:04d}.npz', arrays))
                    del donor_context, arrays
                else:
                    for shift, order, view in data.rotations(row):
                        d = descriptions[i] if shift == 0 else data.describe(instance, view)
                        prefix, mask = frontend.prefix(projected, d)
                        result, audit, arrays = engine.collect(prefix, mask, view, d, order, shift, a.audio, verify and shift == 0)
                        decisions.update({f'r{shift:02d}/'+k: v for k, v in result.items()})
                        views[f'r{shift:02d}'] = dict(order=order, prefix_sha256=tensor_sha(prefix), description_sha256=common.sha(d), audit=audit)
                        if arrays:
                            artifacts.append(storage.save_arrays(directory, f'router_data/row_{i:04d}.npz', arrays))
                item = dict(row_index=i, id=row['id'], sample_sha256=common.sha(row), audio=a.audio,
                            input_provenance=provenance, decisions=decisions, views=views, artifacts=artifacts)
                journal.append(item)
                report.update(rows_completed=i+1, seconds=time.monotonic()-started)
                common.write_json(path, report)
                print(json.dumps(dict(task=a.task, rows=i+1, total=limit, seconds=report['seconds'])), flush=True)
                del item, decisions, views, prefix, mask, result, audit, context, projected
            if model_digest(instance.model) != before:
                raise ValueError('model parameters/buffers changed during inference')
            if config.source_identity() != admitted['bindings']['source'] or common.file_sha(a.metadata_json) != admitted['dataset_audit']['metadata_sha256']:
                raise ValueError('code/metadata changed during task')
            for index in verified:
                if common.file_sha(data.audio_path(a, rows[index])) != plan[index]['encoded_sha256']:
                    raise ValueError('audio changed at end of task')
            checks = [view['audit']['validation']['native_full'] for q in journal.rows for view in q['views'].values()
                      if 'native_full' in view['audit']['validation']]
            endpoint_reviews = [view['audit']['validation']['strength_endpoints'] for q in journal.rows for view in q['views'].values()
                                if 'strength_endpoints' in view['audit']['validation']]
            noop_reviews = [view['audit']['validation']['explicit_causal_noop'] for q in journal.rows for view in q['views'].values()
                            if 'explicit_causal_noop' in view['audit']['validation']]
            report.update(status='SMOKE_PASS' if a.smoke_rows else 'PASS', rows_completed=len(journal.rows), model_state_unchanged=True,
                questions_sha256=common.file_sha(journal.path), decisions_completed=sum(len(q['decisions']) for q in journal.rows),
                decisions_alias_reused=sum('alias_of' in d for q in journal.rows for d in q['decisions'].values()),
                decisions_reused=sum(len(q['decisions']) for q in journal.rows if 'reuse_provenance' in q),
                native_checks=len(checks), native_argmax_mismatches=sum(not c['argmax_equal'] for c in checks),
                native_candidate_argmax_mismatches=sum(not c['candidate_argmax_equal'] for c in checks),
                native_max_abs=max((c['max_abs'] for c in checks), default=None),
                native_max_relative_l2=max((c['relative_l2'] for c in checks), default=None),
                numerical_review_required=any(not c['argmax_equal'] or not c['candidate_argmax_equal'] for c in checks)
                    or any(not c['zero_candidate_equal'] or not c['one_candidate_equal'] for c in endpoint_reviews)
                    or any(not c['candidate_argmax_equal'] for c in noop_reviews),
                max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if str(device).startswith('cuda') else None,
                seconds=time.monotonic()-started)
            common.write_json(path, report)
            if not a.smoke_rows:
                storage.complete(config, directory, a.task)
            print(json.dumps(dict(status=report['status'], task=a.task, rows=report['rows_completed'],
                                  decisions=report['decisions_completed'], numerical_review_required=report['numerical_review_required'])), flush=True)
        except BaseException as exc:
            report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc(), seconds=time.monotonic()-started)
            common.write_json(path, report)
            raise


def _main(config, argv=None):
    bind_gpu_environment()
    common.offline()
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--admission-json', type=Path, required=True)
    arg = p.parse_args(argv)
    doc = json.loads(arg.admission_json.read_text(encoding='utf-8'))
    if (doc.get('seal') != common.sha({k: v for k, v in doc.items() if k != 'seal'})
            or doc.get('source_sha256') != config.source_identity() or doc.get('physical_gpus') != 1):
        raise ValueError('sealed GPU admission changed')
    a = config.resolve(config.parser().parse_args(doc['argv']))
    if a.task != doc['task'] or any(getattr(a, 'expected_'+k+'_sha256') != v for k, v in doc['bindings'].items()):
        raise ValueError('worker binding mismatch')
    hardware = gpu()
    if '3090' not in hardware['name']:
        raise ValueError('this protocol requests an allocated RTX3090')
    run(config, a, hardware)
    return 0


def main(argv=None):
    return _main(config, argv)


if __name__ == "__main__":
    raise SystemExit(main())
