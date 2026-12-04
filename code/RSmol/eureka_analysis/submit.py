"""One allocated four-5090 job after CPU-only input preparation."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from eureka_audio import common
from . import arguments, config, inputs, storage
from .coordinator import hidden_cuda

def command(a,tag):
    name=f'eureka-{a.method}-{a.task}-{common.sha(dict(tag=tag,output=str(a.output_dir)))[:10]}'
    compute=shlex.join(['bash','eureka_analysis/run.sh','evaluate',*arguments.forwarded(a)])
    return ['submit','-p','pdgpu-5090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','32','-m','128G','-g','4','-n','1','-j',name,'-d',str(config.ROOT),
        'JOB=1:1',str(config.ROOT/'log/eureka_analysis'/f'{name}.JOB.log'),'--cmd',compute]

def main(argv=None):
    a=arguments.parse(argv);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    vc=command(a,tag)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a),vc_args=vc,protocol=config.protocol(a.method,a.task))));return 0
    folder=config.ROOT/'log/eureka_analysis';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{tag}.{a.method}.{a.task}.submission.json'
    report=dict(status='FAILED',vc_attempted=False,vc_args=vc,output_dir=str(a.output_dir))
    try:
        with hidden_cuda():
            from eureka_audio.environment import preflight
            report['preflight']=preflight(a)
            if report['preflight']['status']!='READY_FOR_GPU': raise RuntimeError('functional CPU preflight failed')
            manifest=inputs.ensure(a)
        report.update(manifest_sha256=manifest['manifest_sha256'],rows=len(manifest['records']))
        if a.preflight_only: report['status']='READY_FOR_GPU'
        else:
            report['vc_attempted']=True
            result=subprocess.run(['vc',*vc],capture_output=True,text=True,check=False)
            report.update(status='SUBMITTED' if result.returncode==0 else 'FAILED',returncode=result.returncode,
                stdout=result.stdout,stderr=result.stderr)
    except Exception as exc: report.update(error=repr(exc),traceback=traceback.format_exc())
    storage.write_json(path,report)
    print(json.dumps(dict(report,submission_report=str(path)),ensure_ascii=False))
    return int(report['status'] not in ('SUBMITTED','READY_FOR_GPU'))

if __name__=='__main__': raise SystemExit(main())
