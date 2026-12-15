"""Durable generation and both scores; complete reruns never reload the model."""
import json
import os
import time
import traceback
from eureka_audio import common
from . import arguments,data,loading,registry,runtime,scoring,storage

# Exact original producer release, accepted only for explicit complete CPU
# rescoring after the unmapped-GT scoring fix. Never admit legacy generation
# or relax checkpoint, cohort, protocol, raw checksums or first-question proof.
SCORE_ONLY_PRODUCER_SOURCES=frozenset({'ce2c9541de12e7f9a375030334759dd797e4569ebe05b78ce113c5f7996bc3b5'})


def check_bindings(a,actual):
    for key in arguments.BINDINGS:
        expected=getattr(a,'expected_'+key+'_sha256')
        if expected is not None and expected!=actual[key]:raise ValueError('CPU/GPU admission identity differs: '+key)


def identity(a,load_report,audit,prompt):
    actual=dict(checkpoint=load_report['checkpoint_sha256'],catalog=audit['catalog_sha256'],
        prompt=prompt['sha256'],assets=common.sha(audit['assets']),source=arguments.source_identity(),
        environment=common.sha(load_report['environment']))
    check_bindings(a,actual)
    return dict(schema=1,model=a.model,run=registry.MODELS[a.model]['run'],step=registry.STEP,
        benchmark=a.benchmark,checkpoint=str(a.checkpoint),protocol=arguments.protocol(),
        bindings=actual,assets=audit['assets'],environment=load_report['environment'])


def saved(a):
    bound=json.loads((a.output_dir/'run_config.json').read_text(encoding='utf-8'))
    catalog=json.loads((a.output_dir/'input_catalog.json').read_text(encoding='utf-8'))
    records=json.loads((a.output_dir/'official_records.json').read_text(encoding='utf-8'))
    source=bound.get('bindings',{}).get('source')
    source_ok=(source==arguments.source_identity() or (a.score_only and source in SCORE_ONLY_PRODUCER_SOURCES))
    if (bound.get('model')!=a.model or bound.get('benchmark')!=a.benchmark or bound.get('step')!=registry.STEP
            or bound.get('run')!=registry.MODELS[a.model]['run'] or bound.get('protocol')!=arguments.protocol()
            or not source_ok
            or bound['bindings']['catalog']!=common.sha(catalog)
            or bound.get('records_sha256')!=common.sha(records)
            or len(catalog)!=registry.ROWS[a.benchmark] or len(records)!=len(catalog)):
        raise ValueError('saved checkpoint/protocol/source/cohort identity differs')
    check_bindings(a,bound['bindings'])
    # Rescoring can run without weights or source audio. Existing metadata and
    # scoring scripts, when available, must still match the saved evidence.
    for key,path in (('metadata_sha256',a.metadata_json),('scorer_sha256',a.evaluation_script)):
        if path and path.is_file() and bound['assets'].get(key)!=common.file_sha(path):
            raise ValueError('saved scoring/metadata identity differs: '+key)
    return bound,records,catalog


def complete_checks(a,journal):
    if len(journal.rows)!=registry.ROWS[a.benchmark]:raise ValueError('evaluation is incomplete')
    for row in journal.rows:
        if row['generation']['blocks_per_forward']!=registry.MODELS[a.model]['blocks']:
            raise ValueError('saved model architecture differs')
    first=journal.rows[0]['generation'];artifact=first.get('first_logits',{})
    if (first.get('controls',{}).get('status')!='PASS' or first.get('repeat_parity') is not True
            or artifact.get('file')!='first_step_logits.pt'
            or artifact.get('sha256')!=common.file_sha(a.output_dir/'first_step_logits.pt')):
        raise ValueError('first-question forward/repeat evidence is missing or changed')


def score_saved(a):
    bound,records,catalog=saved(a)
    journal=storage.Journal(a.output_dir,catalog,512);complete_checks(a,journal)
    score=scoring.run(a,records,catalog,journal.rows)
    report=dict(status=score['status'],model=a.model,benchmark=a.benchmark,step=registry.STEP,
        rows_completed=len(journal.rows),scoring=score,cpu_rescore=True,run_identity=bound,
        generation_source_sha256=bound['bindings']['source'],scoring_source_sha256=arguments.source_identity(),
        empty_answers=sum(not r['generation']['generated_text'] for r in journal.rows),
        length_stops=sum(r['generation']['stop_reason']=='max_new_tokens' for r in journal.rows))
    common.write_json(a.output_dir/'evaluation_report.json',report)
    return report


def execute(a,device='cuda:0'):
    phase='saved_output';journal=None
    try:
        with storage.output_lock(a.output_dir):
            if (a.output_dir/'run_config.json').exists():
                _,_,catalog=saved(a);journal=storage.Journal(a.output_dir,catalog,512)
                if a.score_only or len(journal.rows)==registry.ROWS[a.benchmark]:return score_saved(a)
            elif a.score_only:raise ValueError('score-only needs complete owned output')
            phase='checkpoint_restore';instance,load_report=loading.load(a,device)
            phase='input_catalog';records,audit,catalog=data.prepare(a)
            prompt=runtime.audit_inputs(instance,catalog)
            bound=identity(a,load_report,audit,prompt);bound['records_sha256']=common.sha(records)
            storage.claim(a.output_dir,bound)
            for name,value in (('model_load_report.json',load_report),('input_catalog.json',catalog),
                               ('official_records.json',records),('input_audit.json',dict(data=audit,prompt=prompt))):
                common.write_json(a.output_dir/name,value)
            journal=storage.Journal(a.output_dir,catalog,512);reused=len(journal.rows)
            phase='generation';count=0
            for sample in data.iterate(a,records):
                index=sample['row_index'];count+=1
                if index>=len(catalog) or data.describe(a,sample)!=catalog[index]:raise ValueError('input changed during generation')
                if index<len(journal.rows):continue
                with data.paths(sample) as paths:
                    if len(paths)!=1:raise ValueError('one native recording per question required')
                    generation=runtime.generate(instance,paths[0],sample['prompt'],verify=index==0)
                    if index==0:
                        repeat=runtime.generate(instance,paths[0],sample['prompt'])
                        if any(generation[k]!=repeat[k] for k in ('generated_token_ids','decoded_token_ids','generated_text','input')):
                            raise ValueError('repeated native generation differs')
                        generation['repeat_parity']=True
                        import torch
                        path=a.output_dir/'first_step_logits.pt';temp=path.with_suffix('.partial')
                        torch.save(generation.pop('_first_logits'),temp);os.replace(temp,path)
                        generation['first_logits']=dict(file=path.name,sha256=common.file_sha(path))
                journal.append(catalog[index],generation)
                print(json.dumps(dict(event='EUREKA_S2_EVAL_PROGRESS',model=a.model,benchmark=a.benchmark,
                    completed=len(journal.rows),expected=len(catalog),text=generation['generated_text']),ensure_ascii=False),flush=True)
            if count!=len(catalog):raise ValueError('incomplete input traversal')
            if arguments.source_identity()!=bound['bindings']['source']:raise ValueError('source changed during evaluation')
            if data.assets(a)!=audit['assets']:raise ValueError('metadata/scorer changed during evaluation')
            del instance
            phase='scoring';report=score_saved(a)
            report.update(cpu_rescore=False,rows_reused=reused)
            common.write_json(a.output_dir/'evaluation_report.json',report)
            return report
    except Exception as exc:
        report=dict(status='FAILED',model=a.model,benchmark=a.benchmark,failed_phase=phase,
                    rows_completed=len(journal.rows) if journal else 0,error=repr(exc),traceback=traceback.format_exc())
        # A lock failure must not modify an output owned by another worker.
        path=a.output_dir.parent/(a.output_dir.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')
        common.write_json(path,report)
        return report


def main(argv=None):
    a=arguments.resolve(arguments.parser().parse_args(argv))
    if a.check_args:
        print(json.dumps(dict(binding=common.printable(a),protocol=arguments.protocol())));return 0
    if not a.score_only:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('use the single-GPU compute submission with one BF16 GPU')
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    report=execute(a)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
