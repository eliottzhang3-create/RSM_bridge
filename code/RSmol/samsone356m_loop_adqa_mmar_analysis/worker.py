"""One model/dataset GPU job; both prompts, resumable boundary and final-readout records."""
import json
import os
import time
import traceback
from samsone_stage1 import common
from . import arguments, config, data, environment, reuse, scoring, storage


def binding_check(a,key,value):
    expected=getattr(a,'expected_'+key+'_sha256')
    if expected is not None and expected!=value:
        raise ValueError(f'{key} changed since submission: expected={expected}, actual={value}')


def execute(a):
    from . import runtime
    start=time.monotonic();claimed=False;journal=None;phase='environment'
    report=dict(status='FAILED',dataset=a.dataset,model=a.model,rows_completed=0,rows_reused=0,
        expected_rows=config.ROWS[a.dataset],gpu_validation='NOT_YET_COMPLETE')
    try:
        env=environment.check();report['environment']=env
        if env['status']!='ENVIRONMENT_READY':raise RuntimeError('existing environment failed functional checks')
        phase='input_admission';catalog,audit=data.prepare(a);report['input_audit']=audit
        for k in ('catalog','assets'):binding_check(a,k,audit[k+'_sha256'])
        phase='strict_model_restore';runner,model=runtime.construct(a,device='cuda:0');report['model_audit']=model
        binding_check(a,'checkpoint',model['checkpoint_sha256'])
        binding_check(a,'model_assets',config.model_assets(model))
        source=config.source_identity();binding_check(a,'source',source)
        phase='native_text_admission';descriptions,text=data.audit_prompts(runner.instance,catalog);report['text_audit']=text
        binding_check(a,'prompts',text['prompts_sha256'])
        phase='native_reuse'
        existing=a.output_dir/'run_config.json'
        previous=json.loads(existing.read_text(encoding='utf-8')) if existing.exists() else {}
        # An old evaluator may finish while this experiment is interrupted.
        # Keep a fresh-generation run fresh on resume instead of changing owners.
        if previous.get('native_reuse',{}).get('status')=='GENERATE_FRESH':
            prior,reuse_audit={},previous['native_reuse']
        else:
            prior,reuse_audit=reuse.load(a,model,audit,catalog,descriptions)
        report['native_reuse']=reuse_audit
        identity=json.loads(json.dumps(dict(schema=1,dataset=a.dataset,model=a.model,protocol=config.protocol(),
            checkpoint_sha256=model['checkpoint_sha256'],initial_checkpoint_sha256=model['initial_checkpoint_sha256'],
            catalog_sha256=audit['catalog_sha256'],assets=audit['assets'],prompts_sha256=text['prompts_sha256'],
            source_sha256=source,tokenizer=model['tokenizer'],text_config=model['text_config'],
            whisper_config=model['whisper_config'],feature_extractor_config=model.get('feature_extractor_config'),native_reuse=reuse_audit,
            environment_versions={c['component']:dict(version=c.get('version'),libsndfile=c.get('libsndfile_version')) for c in env.get('checks',[])},
            cuda_build=env.get('torch_cuda_build'))))
        phase='claim_output';storage.claim_output(a.output_dir,identity);claimed=True
        common.write_json(a.output_dir/'input_catalog.json',catalog)
        common.write_json(a.output_dir/'prompt_catalog.json',descriptions)
        common.write_json(a.output_dir/'input_audit.json',audit)
        common.write_json(a.output_dir/'gold_unavailable.json',[dict(id=r['id'],row_index=r['row_index'],reason=r['gold_unavailable_reason'],
            original=r['official_record']) for r in catalog if not r['gold_slots']])
        phase='resume';journal=storage.Journal(a.output_dir,catalog)
        report['rows_reused']=report['rows_completed']=len(journal.rows)
        score=scoring.matcher(a)
        phase='collect'
        for row,described in zip(catalog,descriptions):
            i=row['row_index']
            if i<len(journal.rows):continue
            report['active_id']=row['id']
            native=runner.capture(data.audio_path(a,row),described['native'])
            traces,arrays={},{}
            for p in config.PROTOCOLS:
                value=native if p=='native' else runner.alternate(native,described[p])
                trace,state=runner.analyze(value,described[p],row,controls=i<12)
                traces[p]=trace
                arrays.update({p+'_'+k:v for k,v in state.items()})
            generation=prior.get(row['id'])
            if generation is None:generation=runner.generate(native,described['native'])
            # IDs and decoded text of reused raws are checked against this exact model's map.
            decoded=runner.instance.model.text_model.tokenizer.decode(
                [runner.instance.model.text_model.tokens_map[j] for j in generation['generated_token_ids']],skip_special_tokens=True).strip()
            if decoded!=generation['generated_text']:raise ValueError('generation token/text decode differs')
            if i==0:
                repeat=runner.generate(native,described['native'])
                generation=dict(generation,native_prefix_repeat=dict(
                    token_ids_equal=generation['generated_token_ids']==repeat['generated_token_ids'],
                    text_equal=generation['generated_text']==repeat['generated_text'],
                    diagnostic_only=True))
            artifact=storage.save_arrays(a.output_dir,i,arrays)
            journal.append(dict(row_index=i,sample=row,generation=generation,native_score=score(row,generation['generated_text']),
                protocols=traces,state_artifact=artifact))
            report['rows_completed']=len(journal.rows)
            if i==0 or (i+1)%10==0:
                common.write_json(a.output_dir/'experiment_report.json',dict(report,status='RUNNING',elapsed_seconds=time.monotonic()-start))
                print(json.dumps(dict(event='BOUNDARY_PROGRESS',dataset=a.dataset,model=a.model,
                    completed=len(journal.rows),expected=len(catalog),id=row['id']),ensure_ascii=False),flush=True)
        phase='complete_scoring'
        report['native_scoring']=scoring.complete(a,catalog,journal.rows)
        if len(journal.rows)!=config.ROWS[a.dataset]:raise ValueError('incomplete all-question coverage')
        if source!=config.source_identity():raise ValueError('implementation changed during extraction')
        _,after=data.prepare(a)
        if after['catalog_sha256']!=audit['catalog_sha256'] or after['assets_sha256']!=audit['assets_sha256']:
            raise ValueError('inputs/scorer changed during extraction')
        diagnostics=[]
        for r in journal.rows[:12]:
            for p,v in r['protocols'].items():
                for name,c in v['controls'].items():
                    if isinstance(c,dict) and c.get('top1_equal') is False:diagnostics.append(dict(id=r['sample']['id'],protocol=p,control=name))
            repeat=r['generation'].get('native_prefix_repeat',{})
            if repeat and not (repeat['token_ids_equal'] and repeat['text_equal']):diagnostics.append(dict(id=r['sample']['id'],control='native_repeat'))
        report.update(status='EXTRACTION_PASS',active_id=None,gpu_validation='COMPLETED_BY_THIS_RUN',
            scientific_status='REVIEW_REQUIRED' if diagnostics else 'READY_FOR_PAIRED_ANALYSIS',diagnostic_disagreements=diagnostics)
    except Exception as exc:
        report.update(failed_phase=phase,error=repr(exc),traceback=traceback.format_exc())
        if hasattr(exc,'errors'):report['admission_errors']=exc.errors
        if journal is not None:report['rows_completed']=len(journal.rows)
    report['elapsed_seconds']=time.monotonic()-start
    path=a.output_dir/'experiment_report.json' if claimed else a.output_dir.parent/(a.output_dir.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')
    common.write_json(path,report)
    return report


def run(a):
    try:
        with storage.output_lock(a.output_dir):result=execute(a)
    except Exception as exc:
        result=dict(status='FAILED',dataset=a.dataset,model=a.model,error=repr(exc),traceback=traceback.format_exc())
        common.write_json(a.output_dir.parent/(a.output_dir.name+f'.lock-failure-{time.time_ns()}.json'),result)
    if result['status']=='EXTRACTION_PASS':
        try:
            from .analyze import analyze
            result['paired_analysis']=analyze(a.output_root,a.dataset)
        except RuntimeError as exc:
            result['paired_analysis']=dict(status='BUSY_OR_RETRY_REQUIRED',error=repr(exc))
        except Exception as exc:
            result['paired_analysis']=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        common.write_json(a.output_dir/'paired_analysis_status.json',result['paired_analysis'])
    return result


def main(argv=None):
    a=arguments.resolve(arguments.parser().parse_args(argv))
    if a.check_args:
        print(json.dumps(dict(binding=common.printable(a),protocol=config.protocol())));return 0
    result=run(a);print(json.dumps(result,ensure_ascii=False),flush=True)
    return int(result['status']!='EXTRACTION_PASS' or result.get('paired_analysis',{}).get('status')=='FAILED')


if __name__=='__main__':raise SystemExit(main())
