"""One visible GPU; model-sequential collection; only compact CPU results are returned."""
import argparse
import gc
import json
import platform
import time
import traceback
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.frontend import bind_gpu_environment,gpu,model_digest,tensor_sha
from . import config,data,storage

def run_model(a,gpu_audit,device='cuda:0'):
    import torch
    from . import preflight,engine,frontend
    instance,rows,descriptions,prior,admitted=preflight.admission(a,device=device)
    front=frontend.Frontend(instance)
    identity=dict(schema=1,variant=a.variant,checkpoint_spec=config.MODELS[a.variant],bindings=admitted['bindings'],
        protocol=config.protocol(),execution=dict(torch=str(torch.__version__),transformers=__import__('transformers').__version__,
            python=platform.python_version(),lm_device=device,frontend_device='cpu',cpu_threads=torch.get_num_threads(),
            gpu_name=gpu_audit['name'],torch_cuda=torch.version.cuda))
    identity=json.loads(json.dumps(identity))
    directory=a.output_dir;started=time.monotonic()
    with storage.output_lock(directory):
        storage.claim_output(directory,identity)
        storage.immutable_json(directory/'input_catalog.json',rows)
        storage.immutable_json(directory/'prompts.json',descriptions)
        storage.immutable_json(directory/'reuse_provenance.json',prior.identity)
        common.write_json(directory/'model_audit.json',admitted)
        report_path=directory/'analysis_report.json'
        journal=storage.Journal(directory,rows)
        if report_path.exists() and json.loads(report_path.read_text(encoding='utf-8')).get('status')=='PASS':
            storage.complete(directory,a.variant)
            print(json.dumps(dict(variant=a.variant,status='PASS_REUSED',rows=len(journal.rows))),flush=True)
            return
        report=dict(status='RUNNING',variant=a.variant,identity_sha256=config.sha(identity),rows_completed=len(journal.rows),gpu=gpu_audit,
            expected_decisions=admitted['decision_count'],prefix_cache_returned=False,traces_returned=False)
        common.write_json(report_path,report)
        initial=model_digest(instance.model);e=engine.Engine(instance)
        try:
            first=len(journal.rows)
            for i in range(first,len(rows)):
                row,d=rows[i],descriptions[i]
                path=(a.audio_root/row['audio_relative']).resolve()
                if not path.is_relative_to(a.audio_root.resolve()): raise ValueError('audio escaped root')
                ameta=frontend.inspect_audio(path)
                cached=prior.load(i,ameta)
                if cached is None:
                    projected,audio_audit=front.correct(path,ameta)
                    prefix,mask=front.prefix(projected,d)
                else:
                    old_prefix,old_mask,audio_audit=cached
                    projected=old_prefix[:,1:51].clone()
                    prefix,mask=front.prefix(projected,d)
                    if not torch.equal(prefix.cpu(),old_prefix) or not torch.equal(mask.cpu(),old_mask):
                        raise ValueError('cached prefix no longer equals native SEP/audio50/text assembly')
                verify=i<3 or i==len(rows)-1 or i==first
                clean,clean_audit=e.collect(prefix,mask,row,d,True,verify)
                clean_audit.update(prefix_sha256=tensor_sha(prefix),mask_sha256=tensor_sha(mask),prompt_sha256=config.sha(d))
                decisions={'clean/'+k:storage.decorate(v,list(range(len(row['choices'])))) for k,v in clean.items()}
                views=dict(clean=clean_audit)
                expected_masks={k:v for k,v in audio_audit['features'].items() if 'mask' in k}
                silent,silence_audit=front.silence(ameta['valid_samples'],expected_masks)
                sp,sm=front.prefix(silent,d)
                result,audit=e.collect(sp,sm,row,d,False,verify)
                decisions.update({'silence/'+k:storage.decorate(v,list(range(len(row['choices'])))) for k,v in result.items()})
                views['silence']=dict(audit,prefix_sha256=tensor_sha(sp),prompt_sha256=config.sha(d),audio=silence_audit)
                for shift,order,view in data.rotations(row):
                    if shift==0: continue
                    rd=data.describe(instance,view);rp,rm=front.prefix(projected,rd)
                    result,audit=e.collect(rp,rm,view,rd,False,verify and shift==1)
                    name=f'rotation_{shift:02d}'
                    decisions.update({name+'/'+k:storage.decorate(v,order) for k,v in result.items()})
                    views[name]=dict(audit,choice_order=order,prompt=rd['normalized'],token_ids=rd['token_ids'],
                        prefix_sha256=tensor_sha(rp),prompt_sha256=config.sha(rd))
                old_comparison=None
                if audio_audit.get('prefix_reused'):
                    old_comparison={k:dict(candidate_logit_max_abs=max(abs(x-y) for x,y in zip(clean[k]['candidate_logits'],audio_audit['old_'+k]['candidate_logits'])),
                        predicted_slot_equal=clean[k]['predicted_slot']==audio_audit['old_'+k]['predicted_slot']) for k in ('full','early')}
                audio_audit={k:v for k,v in audio_audit.items() if k not in ('old_full','old_early')}
                item=dict(row_index=i,id=row['id'],sample_sha256=config.sha(row),decisions=decisions,views=views,
                    audio=dict(ameta,**audio_audit),prior_cpu_vs_current_gpu=old_comparison)
                journal.append(item)
                report.update(rows_completed=len(journal.rows),seconds=time.monotonic()-started)
                common.write_json(report_path,report)
                print(json.dumps(dict(variant=a.variant,rows=i+1,total=len(rows),prefix_reused=audio_audit['prefix_reused'],seconds=report['seconds'])),flush=True)
                del prefix,mask,sp,sm,projected,clean,decisions,views,cached
            if model_digest(instance.model)!=initial: raise ValueError('model parameters/buffers changed')
            if config.source_identity()!=admitted['bindings']['source']: raise ValueError('source changed during collection')
            if config.file_sha(a.metadata_json)!=admitted['dataset_audit']['metadata_sha256']: raise ValueError('metadata changed')
            numerical=[v['validation']['native_full'] for r in journal.rows for v in r['views'].values() if 'native_full' in v.get('validation',{})]
            report.update(status='PASS',rows_completed=len(journal.rows),model_state_unchanged=True,
                decisions_completed=sum(len(r['decisions']) for r in journal.rows),questions_sha256=config.file_sha(journal.path),
                prefix_reused_rows=sum(r['audio']['prefix_reused'] for r in journal.rows),
                native_reference_checks=len(numerical),native_argmax_mismatches=sum(not r['argmax_equal'] for r in numerical),
                numerical_review_required=any(not r['argmax_equal'] for r in numerical),
                max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if str(device).startswith('cuda') else None,seconds=time.monotonic()-started,
                scope='complete_MMAR_first_answer_letter_diagnostics; no_training_no_official_generation')
            common.write_json(report_path,report);storage.complete(directory,a.variant)
        except BaseException as exc:
            report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started)
            common.write_json(report_path,report)
            raise

def main(argv=None):
    bind_gpu_environment();common.offline()
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--admission-json',type=Path,required=True)
    a=p.parse_args(argv);document=json.loads(a.admission_json.read_text(encoding='utf-8'))
    if (document.get('seal')!=config.sha({k:v for k,v in document.items() if k!='seal'}) or
        document.get('source_sha256')!=config.source_identity() or document.get('physical_gpus')!=1 or
        document.get('schema')!=1 or not 1<=len(document.get('jobs',[]))<=2): raise ValueError('invalid sealed CPU admission')
    selected=[config.resolve(config.parser().parse_args(j['argv'])) for j in document['jobs']]
    if len({j.variant for j in selected})!=len(selected): raise ValueError('duplicate variant')
    device=gpu();failures=[]
    for job,item in zip(selected,document['jobs']):
        if job.variant!=item['variant'] or any(getattr(job,'expected_'+k+'_sha256')!=v for k,v in item['bindings'].items()): raise ValueError('sealed model bindings differ')
        try:
            torch.cuda.reset_peak_memory_stats(0);run_model(job,device)
        except Exception as exc:
            traceback.print_exc();failures.append(dict(variant=job.variant,error=repr(exc)))
        finally: gc.collect();torch.cuda.empty_cache()
    print(json.dumps(dict(status='FAILED' if failures else 'ALL_PASS',failures=failures)),flush=True)
    return int(bool(failures))

if __name__=='__main__': raise SystemExit(main())
