"""CPU strict restore + full input/prompt admission, then one independent 3090 job."""
from datetime import datetime
import gc
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis import data
from . import arguments, config


def command(a,tag):
    name='356m-adqa-g3-'+common.sha(tag)[:10]
    compute=shlex.join(['bash','samsone356m_adqa_gate_sweep/run.sh','worker',*arguments.forwarded(a)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/samsone356m_adqa_gate_sweep'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    p=arguments.parser(submission=True);a=arguments.resolve(p.parse_args(argv))
    if a.check_args and a.preflight_only:p.error('choose preview or CPU preflight')
    if a.report is not None and a.report.exists():p.error('submission report already exists')
    tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        print(json.dumps(dict(binding=common.printable(a),vc_args=command(a,tag),protocol=config.protocol())));return 0
    from . import runtime
    from .worker import binding_check, environment
    folder=common.ROOT/'log/samsone356m_adqa_gate_sweep';folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/f'{tag}.submission.json'
    report=dict(status='FAILED',vc_attempted=False,output_dir=str(a.output_dir));runner=None
    try:
        report['environment']=environment.check()
        if report['environment']['status']!='ENVIRONMENT_READY':raise RuntimeError('existing environment failed functional checks')
        catalog,input_audit=data.prepare(a);report['input_audit']=input_audit
        runner,model=runtime.construct(a,device='cpu');report['model_audit']=model
        _,text=data.audit_prompts(runner.instance,catalog);report['text_audit']=text
        values=dict(source=config.source_identity(),catalog=input_audit['catalog_sha256'],assets=input_audit['assets_sha256'],
            prompts=text['prompts_sha256'],checkpoint=model['checkpoint_sha256'],model_assets=config.model_assets(model))
        for key,value in values.items():
            binding_check(a,key,value);setattr(a,'expected_'+key+'_sha256',value)
        del runner;runner=None;gc.collect()
        report.update(status='READY_FOR_GPU',bindings=values)
        common.write_json(path,report)
        if not a.preflight_only:
            report.update(vc_attempted=True,vc_args=command(a,tag))
            process=subprocess.run(['vc',*report['vc_args']],capture_output=True,text=True,check=False)
            report.update(status='SUBMITTED' if process.returncode==0 else 'FAILED',returncode=process.returncode,
                stdout=process.stdout,stderr=process.stderr)
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        if hasattr(exc,'errors'):report['admission_errors']=exc.errors
    finally:
        del runner;gc.collect()
    common.write_json(path,report);print(json.dumps(dict(report,submission_report=str(path)),ensure_ascii=False),flush=True)
    return int(report['status'] not in ('SUBMITTED','READY_FOR_GPU'))


if __name__=='__main__':raise SystemExit(main())
