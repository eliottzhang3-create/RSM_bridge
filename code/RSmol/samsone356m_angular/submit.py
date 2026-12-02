"""Submit exactly one full-cohort angular experiment on pdgpu-3090 / four GPUs."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common, environment
from . import config, arguments, inputs, storage


def command(a, tag):
    digest=common.sha(dict(tag=tag,task=a.task,output=str(a.output_dir)))[:10]
    name=f'samsone356m-angular-{a.task}-{digest}'
    compute=shlex.join(['bash','samsone356m_angular/run.sh','evaluate',*arguments.forwarded(a)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','32','-m','128G','-g',str(config.WORLD),'-n','1','-j',name,'-d',str(common.ROOT),
        'JOB=1:1',str(common.ROOT/'log/samsone356m_angular'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    a=arguments.parse(argv);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    vc=command(a,tag)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a),vc_args=vc,protocol=config.protocol(a.task)),ensure_ascii=False));return 0
    folder=common.ROOT/'log/samsone356m_angular';folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/f'{tag}.{a.task}.submission.json'
    if path.exists():raise FileExistsError(path)
    report=dict(status='FAILED',vc_attempted=False,output_dir=str(a.output_dir),vc_args=vc)
    try:
        report['environment']=environment.check()
        if report['environment']['status']!='ENVIRONMENT_READY':raise RuntimeError('functional environment preflight failed')
        from .knees import locate
        report['kneedle_probe']=locate([1.,.5,.25,.125,.0625,.03125])
        common.validate_whisper_reference(a.whisper_dir)
        if not a.checkpoint.is_file():raise FileNotFoundError(a.checkpoint)
        from .model import validate_assets
        report['assets']=validate_assets(a)
        manifest=inputs.ensure(a)
        report.update(manifest_sha256=manifest['manifest_sha256'],rows=len(manifest['records']))
        if a.preflight_only:report['status']='READY_FOR_GPU'
        else:
            report['vc_attempted']=True
            completed=subprocess.run(['vc',*vc],capture_output=True,text=True,check=False)
            report.update(status='SUBMITTED' if completed.returncode==0 else 'FAILED',returncode=completed.returncode,
                          stdout=completed.stdout,stderr=completed.stderr)
    except Exception as exc:report.update(error=repr(exc),traceback=traceback.format_exc())
    storage.write_json(path,report)
    print(json.dumps(dict(report,submission_report=str(path)),ensure_ascii=False))
    return int(report['status'] not in ('SUBMITTED','READY_FOR_GPU'))


if __name__=='__main__':raise SystemExit(main())
