"""Single GPU, model-sequential collection, cross-fit static interventions and resume."""
import argparse
import gc
import json
import platform
import time
import traceback
from pathlib import Path
from samsone_stage1 import common
from . import config, storage


def run_model(a, gpu_audit, device='cuda:0', execution_mode='scheduled_single_gpu'):
    from . import preflight, frontend, engine, calibration
    import numpy as np
    import torch
    started = time.monotonic()
    instance,rows,descriptions,admitted = preflight.admission(a,device=device)
    device_type = torch.device(device).type
    bindings = admitted['bindings']
    identity = dict(schema=1,model=a.model,checkpoint_spec=config.MODELS[a.model],
        checkpoint_sha256=bindings['checkpoint'],checkpoint_bytes=admitted['model']['checkpoint_bytes'],
        catalog_sha256=bindings['catalog'],prompts_sha256=bindings['prompts'],
        assets_sha256=bindings['assets'],source_sha256=bindings['source'],protocol=storage.protocol_json(),
        execution=dict(torch=str(torch.__version__),transformers=__import__('transformers').__version__,
            python=platform.python_version(),device_name=gpu_audit['name'],torch_cuda=torch.version.cuda,
            device_type=device_type,execution_mode=execution_mode,cpu_threads=torch.get_num_threads(),
            dtype='float32',tf32=False,amp=False,use_cache=False))
    root = a.output_dir
    with storage.output_lock(root):
        storage.claim_output(root,identity)
        storage.immutable_json(root/'input_catalog.json',rows)
        storage.immutable_json(root/'prompts.json',descriptions)
        # Informational paths/env may vary by mount/node; scientific identity above does not.
        common.write_json(root/'model_audit.json',dict(admitted,gpu=gpu_audit))
        report_path = root/'analysis_report.json'
        if report_path.exists() and json.loads(report_path.read_text(encoding='utf-8')).get('status') == 'PASS':
            storage.complete(root,a.model)
            print(json.dumps(dict(model=a.model,status='PASS_REUSED',rows=1000)),flush=True)
            return
        report = dict(status='RUNNING',model=a.model,identity_sha256=config.sha(identity),rows_completed=0,
            conditions=config.conditions(a.model),gpu=gpu_audit,prefix_cache_returned=False)
        common.write_json(report_path,report)
        initial_state = frontend.model_digest(instance.model)
        e = engine.Engine(instance,a.model)
        try:
            observations = storage.Journal(root,rows,a.model)
            final = storage.Journal(root,rows,a.model,True)
            if len(final.rows) > len(observations.rows):
                raise ValueError('final questions exceed natural observations')
            first_new = len(observations.rows)
            for i in range(first_new,len(rows)):
                sample,description = rows[i],descriptions[i]
                audio_path = (a.audio_root/sample['audio_relative']).resolve()
                if not audio_path.is_relative_to(a.audio_root.resolve()):
                    raise ValueError('audio escaped configured root')
                capture_description = dict(description,_prompt=sample['prompt'])
                prefix,mask,audio = frontend.capture(instance,audio_path,capture_description)
                verify = i < 3 or i == len(rows)-1 or i == first_new
                decisions,arrays,validation = e.collect(prefix,mask,sample,description,verify)
                item = dict(row_index=i,id=sample['id'],sample_sha256=config.sha(sample),
                    decisions=decisions,audio=audio,validation=validation,prompt_sha256=config.sha(description))
                if a.model == 'mesh':
                    item['trace_artifact'] = storage.save_arrays(root,f'traces/row_{i:05d}.npz',arrays)
                    item['prefix_cache'] = storage.save_arrays(root,f'prefix_cache/row_{i:05d}.npz',
                        dict(prefix=prefix.detach().cpu().numpy(),mask=mask.detach().cpu().numpy()))
                observations.append(item)
                del prefix,mask
                report.update(phase='natural',natural_rows=len(observations.rows),seconds=time.monotonic()-started)
                if i % 10 == 0 or i == len(rows)-1:
                    common.write_json(report_path,report)
                    print(json.dumps(dict(model=a.model,phase='natural',rows=i+1,total=len(rows)),ensure_ascii=False),flush=True)
            profile = None
            if a.model == 'mesh':
                profile = calibration.build(root,rows,descriptions,observations.rows)
                profile = json.loads(json.dumps(profile))
                storage.immutable_json(root/'calibration.json',profile)
            for i in range(len(final.rows),len(rows)):
                item = dict(observations.rows[i])
                item.pop('record_sha256')
                if a.model == 'mesh':
                    cached = storage.load_arrays(root,item['prefix_cache'])
                    prefix = torch.from_numpy(cached['prefix']).to(instance.device)
                    mask = torch.from_numpy(cached['mask']).to(instance.device)
                    if frontend.tensor_sha(prefix) != item['audio']['prefix_sha256'] or frontend.tensor_sha(mask) != item['audio']['mask_sha256']:
                        raise ValueError('cached model prefix differs from original native prefix')
                    static = e.collect_static(prefix,mask,rows[i],descriptions[i],profile['profiles'][rows[i]['fold']])
                    item['decisions'] = dict(item['decisions'],**static)
                    item['calibration_sha256'] = config.sha(profile)
                    # Retain the cache digest for provenance, but final journals and
                    # transfer validation never need the remote-only cache payload.
                    item['prefix_cache_provenance'] = item.pop('prefix_cache')
                    del prefix,mask,cached
                final.append(item)
                report.update(phase='static' if profile else 'finalize',rows_completed=len(final.rows),
                              seconds=time.monotonic()-started)
                if i % 10 == 0 or i == len(rows)-1:
                    common.write_json(report_path,report)
                    print(json.dumps(dict(model=a.model,phase=report['phase'],rows=i+1,total=len(rows))),flush=True)
            if frontend.model_digest(instance.model) != initial_state:
                raise ValueError('parameters/persistent or nonpersistent buffers changed during analysis')
            if config.source_identity() != bindings['source'] or config.file_sha(a.metadata_json) != admitted['dataset_audit']['metadata_sha256']:
                raise ValueError('source or metadata changed during GPU job')
            reference_rows = [row['validation'] for row in final.rows if row.get('validation',{}).get('status') in ('PASS','RECORDED')]
            reference_mismatches = sum(not row['full_vocab_argmax_equal'] for row in reference_rows)
            report.update(status='PASS',phase='complete',rows_completed=len(final.rows),
                natural_rows=len(observations.rows),model_state_unchanged=True,
                questions_sha256=config.file_sha(root/'questions.jsonl'),seconds=time.monotonic()-started,
                audio_encodings=len(observations.rows),calibration_sha256=config.sha(profile) if profile else None,
                max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if device_type == 'cuda' else None,
                numerical_policy='diagnostic_only_no_tolerance_gate',native_reference_rows=len(reference_rows),
                native_reference_argmax_mismatches=reference_mismatches,
                numerical_review_required=bool(reference_mismatches),
                inference_scope='all1000_native_prompt_first_answer_letter; no_free_generation_or_official_score')
            common.write_json(report_path,report)
            storage.complete(root,a.model)
            print(json.dumps(dict(model=a.model,status='MMAR_ANALYSIS_PASS',rows=len(final.rows))),flush=True)
        except BaseException as exc:
            report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started)
            common.write_json(report_path,report)
            raise


def main(argv=None):
    from . import frontend
    frontend.bind_gpu_environment()
    common.offline()
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--admission-json',type=Path,required=True)
    a = p.parse_args(argv)
    document = json.loads(a.admission_json.read_text(encoding='utf-8'))
    if (document.get('seal') != config.sha({k:v for k,v in document.items() if k != 'seal'})
        or document.get('source_sha256') != config.source_identity() or document.get('schema') != 1
        or document.get('physical_gpus') != 1 or not 1 <= len(document.get('jobs',[])) <= 2):
        raise ValueError('sealed CPU admission changed or invalid')
    selected = [config.resolve(config.parser().parse_args(j['argv'])) for j in document['jobs']]
    if len({j.model for j in selected}) != len(selected):
        raise ValueError('duplicate model in one job')
    device = frontend.gpu()
    print(json.dumps(dict(status='GPU_BINDING',**device)),flush=True)
    failures = []
    for job,item in zip(selected,document['jobs']):
        if job.model != item['model'] or any(getattr(job,'expected_'+k+'_sha256') != v for k,v in item['bindings'].items()):
            raise ValueError('CPU model/argument binding differs')
        try:
            torch.cuda.reset_peak_memory_stats(0)
            run_model(job,device)
        except Exception as exc:
            traceback.print_exc();failures.append(dict(model=job.model,error=repr(exc)))
        finally:
            gc.collect();torch.cuda.empty_cache()
    print(json.dumps(dict(status='FAILED' if failures else 'ALL_ANALYSIS_PASS',failures=failures)),flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
