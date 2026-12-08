"""CPU admission followed by exactly one single-3090 vc submission."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from . import arguments, config, storage


def command(a, tag):
    name = 's356-specialist-'+common.sha(dict(tag=tag, output=str(a.output_dir)))[:10]
    compute = shlex.join(['bash', config.NAME+'/run.sh', 'extract', *arguments.forwarded(a)])
    return ['submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name,
            '-d', str(config.ROOT), 'JOB=1:1', str(config.ROOT/'log'/config.NAME/(name+'.JOB.log')),
            '--cmd', compute]


def main(argv=None):
    a = arguments.parse(argv)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
    cmd = command(a, tag)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a), protocol=config.protocol(), vc_args=cmd)))
        return 0
    path = a.report or config.ROOT/'log'/config.NAME/(tag+'.submission.json')
    if path.exists():
        raise FileExistsError(path)
    report = dict(status='FAILED', vc_attempted=False, vc_args=cmd)
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        from .admission import check
        ready, manifest = check(a)
        if ready['status'] != 'READY_FOR_GPU':
            raise ValueError('CPU admission is not ready')
        with storage.lock(a.output_dir):
            storage.claim(a.output_dir, ready['binding'])
            storage.freeze(a.output_dir/'input_manifest.json', manifest)
        report.update(admission=ready, rows=len(manifest['records']), split=manifest['split'])
        if a.preflight_only:
            report['status'] = 'READY_FOR_GPU'
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            report['vc_attempted'] = True
            result = subprocess.run(['vc', *cmd], capture_output=True, text=True, check=False)
            report.update(status='SUBMITTED' if result.returncode == 0 else 'FAILED',
                          returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        if hasattr(exc, 'gold_audit'):
            report['gold_audit'] = exc.gold_audit
    common.write_json(path, report)
    print(json.dumps(dict(report, submission_report=str(path)), ensure_ascii=False))
    return int(report['status'] not in ('SUBMITTED', 'READY_FOR_GPU'))


if __name__ == '__main__':
    raise SystemExit(main())
