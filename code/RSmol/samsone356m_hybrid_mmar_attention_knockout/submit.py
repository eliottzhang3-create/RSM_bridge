"""CPU admission, release model, then one 3090 job; no installations or remote execution locally."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from . import arguments,config


def command(a,tag):
    name='s356-hybrid-ko-mmar-'+common.sha(dict(tag=tag,output=str(a.output_dir)))[:10]
    compute=shlex.join(['bash','samsone356m_hybrid_mmar_attention_knockout/run.sh','evaluate',*arguments.forwarded(a)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(config.ROOT),'JOB=1:1',
        str(config.ROOT/'log/samsone356m_hybrid_mmar_attention_knockout'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    a=arguments.parse(argv);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:print(json.dumps(dict(arguments=common.printable(a),conditions=config.conditions(a.window_width,a.path),
        protocol=config.protocol(a.window_width,a.path),vc_args=command(a,tag))));return 0
    path=a.report or config.ROOT/'log/samsone356m_hybrid_mmar_attention_knockout'/f'{tag}.submission.json'
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    (config.ROOT/'log/samsone356m_hybrid_mmar_attention_knockout').mkdir(parents=True,exist_ok=True)
    report=dict(status='FAILED',vc_attempted=False)
    try:
        os.environ['CUDA_VISIBLE_DEVICES']=''
        from .admission import check
        ready,manifest=check(a)
        if ready['status']!='READY_FOR_GPU':raise ValueError('CPU admission not ready')
        report.update(admission=ready,rows=len(manifest['records']),conditions=44)
        if a.preflight_only:report['status']='READY_FOR_GPU'
        else:
            report.update(vc_attempted=True,vc_args=command(a,tag))
            completed=subprocess.run(['vc',*report['vc_args']],capture_output=True,text=True,check=False)
            report.update(status='SUBMITTED' if completed.returncode==0 else 'FAILED',returncode=completed.returncode,
                stdout=completed.stdout,stderr=completed.stderr)
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc())
        for k in ('gold_audit','input_mismatch'):
            if hasattr(exc,k):report[k]=getattr(exc,k)
    common.write_json(path,report);print(json.dumps(dict(report,submission_report=str(path))),flush=True)
    return int(report['status'] not in ('SUBMITTED','READY_FOR_GPU'))


if __name__=='__main__':raise SystemExit(main())
