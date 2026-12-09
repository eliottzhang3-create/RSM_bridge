"""Self-contained GPU extraction and automatic CPU analysis, no native reuse."""
import json
import os
import time
import traceback
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis import data, environment
from . import arguments, config, storage


def binding_check(a,key,value):
    expected=getattr(a,'expected_'+key+'_sha256')
    if expected is not None and expected!=value:raise ValueError(key+' changed since CPU submission')


def execute(a):
    from . import runtime
    started=time.monotonic();phase='environment';claimed=False;journal=None
    report=dict(status='FAILED',dataset='adqa',model='loop',expected_rows=config.ROWS,
        expected_conditions=config.ROWS*10,rows_completed=0,conditions_completed=0,gpu_validation='NOT_COMPLETE')
    try:
        env=environment.check();report['environment']=env
        if env['status']!='ENVIRONMENT_READY':raise RuntimeError('existing environment failed functional checks')
        phase='inputs';catalog,audit=data.prepare(a);report['input_audit']=audit
        for key in ('catalog','assets'):binding_check(a,key,audit[key+'_sha256'])
        phase='strict_model_restore';runner,model=runtime.construct(a,device='cuda:0');report['model_audit']=model
        binding_check(a,'checkpoint',model['checkpoint_sha256']);binding_check(a,'model_assets',config.model_assets(model))
        source=config.source_identity();binding_check(a,'source',source)
        phase='prompt_audit';descriptions,text=data.audit_prompts(runner.instance,catalog);report['text_audit']=text
        binding_check(a,'prompts',text['prompts_sha256'])
        identity=config.serialized_config(dict(schema=1,protocol=config.protocol(),source_sha256=source,
            source_inventory=config.source_inventory(),checkpoint_sha256=model['checkpoint_sha256'],
            initial_checkpoint_sha256=model['initial_checkpoint_sha256'],catalog_sha256=audit['catalog_sha256'],
            prompts_sha256=text['prompts_sha256'],assets=audit['assets'],model_assets_sha256=config.model_assets(model),
            tokenizer=model['tokenizer'],text_config=model['text_config'],whisper_config=model['whisper_config'],
            feature_extractor_config=model.get('feature_extractor_config'),
            environment_versions={c['component']:dict(version=c.get('version'),libsndfile=c.get('libsndfile_version')) for c in env.get('checks',[])},
            cuda_build=env.get('torch_cuda_build')))
        phase='claim_output';storage.claim_output(a.output_dir,identity);claimed=True
        common.write_json(a.output_dir/'input_catalog.json',catalog);common.write_json(a.output_dir/'prompt_catalog.json',descriptions)
        common.write_json(a.output_dir/'input_audit.json',audit)
        phase='resume';journal=storage.Journal(a.output_dir,catalog,descriptions)
        report['conditions_reused']=len(journal.rows)
        phase='sweep'
        for row,described in zip(catalog,descriptions):
            i=row['row_index']
            if (i+1)*10<=len(journal.rows):continue
            report['active_id']=row['id']
            native=runner.capture(data.audio_path(a,row),described['native'])
            for p in config.PROTOCOLS:
                done=journal.completed(i,p)
                if len(done)==5:continue
                value=native if p=='native' else runner.alternate(native,described[p])
                runner.sweep(value,described[p],row,controls=i<12,completed=done,
                    on_condition=lambda c,result,i=i,p=p:journal.append(i,p,c,result))
            report.update(rows_completed=len(journal.rows)//10,conditions_completed=len(journal.rows))
            if i==0 or (i+1)%10==0:
                common.write_json(a.output_dir/'experiment_report.json',dict(report,status='RUNNING',elapsed_seconds=time.monotonic()-started))
                print(json.dumps(dict(event='GATE_SWEEP_PROGRESS',rows=report['rows_completed'],conditions=len(journal.rows),id=row['id'])),flush=True)
        phase='final_identity_check'
        if len(journal.rows)!=config.ROWS*10 or source!=config.source_identity():raise ValueError('coverage/source changed')
        _,after=data.prepare(a)
        if any(audit[k]!=after[k] for k in ('catalog_sha256','assets_sha256')):raise ValueError('input identity changed')
        diagnostics=storage.diagnostic_disagreements(journal.rows)
        report.update(status='EXTRACTION_PASS',active_id=None,rows_completed=config.ROWS,conditions_completed=config.ROWS*10,
            gpu_validation='COMPLETED_BY_THIS_RUN',diagnostic_disagreements=diagnostics,
            scientific_status='REVIEW_REQUIRED' if diagnostics else 'READY_FOR_PAIRED_ANALYSIS')
    except Exception as exc:
        report.update(failed_phase=phase,error=repr(exc),traceback=traceback.format_exc())
        if hasattr(exc,'errors'):report['admission_errors']=exc.errors
        if journal is not None:report.update(conditions_completed=len(journal.rows),rows_completed=len(journal.rows)//10)
    report['elapsed_seconds']=time.monotonic()-started
    path=a.output_dir/'experiment_report.json' if claimed else a.output_dir.parent/(a.output_dir.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')
    common.write_json(path,report)
    return report


def run(a):
    try:
        with storage.output_lock(a.output_dir):result=execute(a)
    except Exception as exc:
        return dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    if result['status']=='EXTRACTION_PASS':
        try:
            from .analyze import analyze
            result['analysis']=analyze(a.output_dir)
        except Exception as exc:
            result['analysis']=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        common.write_json(a.output_dir/'analysis_status.json',result['analysis'])
    return result


def main(argv=None):
    a=arguments.resolve(arguments.parser().parse_args(argv))
    if a.check_args:
        print(json.dumps(dict(binding=common.printable(a),protocol=config.protocol())));return 0
    result=run(a);print(json.dumps(result,ensure_ascii=False),flush=True)
    return int(result['status']!='EXTRACTION_PASS' or result.get('analysis',{}).get('status')=='FAILED')


if __name__=='__main__':raise SystemExit(main())
