"""CPU admission followed by exactly one four-GPU vc job."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from . import arguments, config


def command(a, tag):
    name = f's356-revert-{a.target}-'+common.sha(dict(tag=tag, output=str(a.output_dir)))[:12]
    compute = shlex.join(['bash','samsone356m_layer_reversion/run.sh','evaluate',*arguments.forwarded(a)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c','32','-m','128G','-g','4','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
            str(common.ROOT/'log/samsone356m_layer_reversion'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    a = arguments.parse(argv)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    vc = command(a, tag)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a), vc_args=vc, protocol=config.protocol(),
                              conditions=config.conditions(a.target))))
        return 0
    path = a.report or common.ROOT/'log/samsone356m_layer_reversion'/f'{tag}.submission.json'
    if path.exists():
        raise FileExistsError(path)
    report = dict(status='FAILED', vc_attempted=False, output_dir=str(a.output_dir), vc_args=vc)
    try:
        # This process runs on the login node; CPU-only admission never reserves CUDA.
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        from .admission import check
        ready, _ = check(a)
        report['admission'] = ready
        if ready.get('status') != 'READY_FOR_GPU':
            raise RuntimeError('CPU admission did not return READY_FOR_GPU')
        if a.preflight_only:
            report['status'] = 'READY_FOR_GPU'
        else:
            report['vc_attempted'] = True
            result = subprocess.run(['vc',*vc], capture_output=True, text=True, check=False)
            report.update(status='SUBMITTED' if result.returncode == 0 else 'FAILED',
                          returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    common.write_json(path, report)
    print(json.dumps(dict(report, submission_report=str(path)), ensure_ascii=False))
    return int(report['status'] not in ('SUBMITTED','READY_FOR_GPU'))


if __name__ == '__main__':
    raise SystemExit(main())
