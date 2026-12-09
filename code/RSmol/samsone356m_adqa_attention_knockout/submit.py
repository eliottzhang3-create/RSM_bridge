"""CPU admission, then exactly one single-3090 submission per model/path."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from . import config,arguments


def command(a,tag):
    short=dict(question_to_options='qo',question_to_answer='qy',audio_to_answer='ay',audio_to_question='aq')[a.intervention]
    name=f's356-adqa-ko-{a.model}-{short}-'+common.sha(dict(tag=tag,output=str(a.output_dir)))[:10]
    compute=shlex.join(['bash','samsone356m_adqa_attention_knockout/run.sh','evaluate',*arguments.forwarded(a)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(config.ROOT),'JOB=1:1',
        str(config.ROOT/'log/samsone356m_adqa_attention_knockout'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    a=arguments.parse(argv);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    cmd=command(a,tag)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a),conditions=config.conditions(a.window_width,a.intervention),vc_args=cmd)));return 0
    path=a.report or config.ROOT/'log/samsone356m_adqa_attention_knockout'/f'{tag}-{a.model}-{a.intervention}.submission.json'
    if path.exists():raise FileExistsError(path)
    report=dict(status='FAILED',vc_attempted=False,vc_args=cmd)
    try:
        os.environ['CUDA_VISIBLE_DEVICES']=''
        from .admission import check
        ready,manifest=check(a)
        if ready['status']!='READY_FOR_GPU':raise ValueError('CPU admission not ready')
        report.update(admission=ready,rows=len(manifest['records']),input_audit=manifest.get('audit'))
        if a.preflight_only:report['status']='READY_FOR_GPU'
        else:
            path.parent.mkdir(parents=True,exist_ok=True);report['vc_attempted']=True
            completed=subprocess.run(['vc',*cmd],capture_output=True,text=True,check=False)
            report.update(status='SUBMITTED' if completed.returncode==0 else 'FAILED',returncode=completed.returncode,
                          stdout=completed.stdout,stderr=completed.stderr)
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc())
        if hasattr(exc,'input_mismatch'):report['input_mismatch']=exc.input_mismatch
    common.write_json(path,report);print(json.dumps(dict(report,submission_report=str(path))))
    return int(report['status'] not in ('SUBMITTED','READY_FOR_GPU'))


if __name__=='__main__':raise SystemExit(main())
