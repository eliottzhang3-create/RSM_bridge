"""One single4090 job after CPU admission; preview has no ML imports or asset reads."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from . import arguments, contract, io


def command(a, config_path, tag):
    name = 's356-lncal-' + io.digest(dict(tag=tag, output=str(a.output_dir)))[:12]
    script = shlex.join(['bash', 'samsone356m_s2_option_logitnorm_calibration/run.sh',
                         'run', '--config', str(config_path)])
    return ['submit', '-p', 'pdgpu-4090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name, '-d', str(contract.ROOT),
        'JOB=1:1', str(contract.ROOT / 'log/samsone356m_option_logitnorm_calibration' / (name+'.JOB.log')),
        '--cmd', script]


def main(argv=None):
    a = arguments.parse(argv)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_{os.getpid()}'
    folder = contract.ROOT / 'log/samsone356m_option_logitnorm_calibration'
    handoff = folder / (tag+'.config.json')
    if a.check_args:
        print(json.dumps(dict(arguments=arguments.printable(a), protocol=contract.protocol(),
                              vc_args=command(a, handoff, tag)), allow_nan=False))
        return 0
    report = dict(status='FAILED', vc_attempted=False)
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        from .admission import check
        ready, manifest = check(a)
        if ready.get('status') != 'READY_FOR_GPU':
            raise ValueError('CPU admission is not ready')
        config = io.sealed(dict(arguments=arguments.asset_arguments(a), binding=ready['binding'],
                                input_manifest=manifest, phase=1))
        io.write(handoff, config)
        report.update(status='READY_FOR_GPU', config=str(handoff), output_dir=str(a.output_dir),
                      samples=contract.SAMPLES, initialization='released_checkpoint_fresh_gate')
        if not a.preflight_only:
            report.update(vc_attempted=True, vc_args=command(a, handoff, tag))
            done = subprocess.run(['vc', *report['vc_args']], capture_output=True, text=True, check=False)
            report.update(status='SUBMITTED' if done.returncode == 0 else 'FAILED',
                          returncode=done.returncode, stdout=done.stdout, stderr=done.stderr)
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
    io.write(folder / (tag+'.submission.json'), report)
    print(json.dumps(report, allow_nan=False), flush=True)
    return int(report['status'] not in ('SUBMITTED', 'READY_FOR_GPU'))


if __name__ == '__main__':
    raise SystemExit(main())
