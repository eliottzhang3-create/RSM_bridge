"""Plan/CPU-check/submit two independent single-card jobs; no ML imports here."""
from datetime import datetime
import json
import os
import shlex
import subprocess
import sys
from . import config as c


def command(job, config_path, tag):
    name = 'speech-sdeval-'+job.model+'-'+c.sha(dict(tag=tag, model=job.model))[:12]
    log = c.ROOT/'log/samsone_speech_sdeval_generation'/f'{name}.JOB.log'
    compute = shlex.join(['bash', 'samsone_speech_sdeval_generation/run.sh', 'worker', '--config', str(config_path)])
    return ['vc', 'submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name,
        '-d', str(c.ROOT), 'JOB=1:1', str(log), '--cmd', compute]


def main(argv=None):
    args = c.parse(argv); jobs = c.jobs(args)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
    folder = c.ROOT/'log/samsone_speech_sdeval_generation'
    if args.check_args:
        for j in jobs:
            print(json.dumps(dict(args=c.serial_args(j), protocol=c.PROTOCOL,
                command=command(j, folder/(tag+'_'+j.model+'.config.json'), tag)), ensure_ascii=False))
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder/(tag+'.submission.json')
    report = dict(status='CPU_PREFLIGHT', jobs=[])
    # Each CPU subprocess exits and frees the model before ANY vc submission.
    for j in jobs:
        config_path = folder/(tag+'_'+j.model+'.config.json')
        request = folder/(tag+'_'+j.model+'.request.json')
        c.write_json(request, c.serial_args(j))
        item = dict(model=j.model, output_dir=str(j.output_dir), config=str(config_path), status='FAILED', vc_attempted=False)
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            result = subprocess.run([sys.executable, '-u', '-B', '-m', 'samsone_speech_sdeval_generation.preflight',
                '--request', str(request), '--config', str(config_path)], cwd=c.ROOT, env=env, check=False)
            if result.returncode:
                raise RuntimeError('CPU preflight failed; inspect traceback above, returncode='+str(result.returncode))
            from .preflight import load
            _, checked = load(config_path)
            if checked['binding']['model'] != j.model or checked['args'] != c.serial_args(j):
                raise ValueError('CPU result belongs to a different request')
            item.update(status='READY_FOR_GPU', prompt=checked['prompt'])
        except Exception as e:
            item['error'] = repr(e)
        report['jobs'].append(item); c.write_json(report_path, report)
    ready = [i for i in report['jobs'] if i['status'] == 'READY_FOR_GPU']
    if len(ready) == 2 and ready[0]['prompt'] != ready[1]['prompt']:
        for i in ready:
            i.update(status='FAILED', error='cross-model fixed prompt differs')
    for j, item in zip(jobs, report['jobs']):
        if args.preflight_only or item['status'] != 'READY_FOR_GPU':
            continue
        item.update(vc_attempted=True, command=command(j, item['config'], tag))
        try:
            result = subprocess.run(item['command'], cwd=c.ROOT, capture_output=True, text=True, check=False)
            item.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
                        status='SUBMITTED' if result.returncode == 0 else 'FAILED')
        except Exception as e:
            item.update(status='FAILED', error=repr(e))
        c.write_json(report_path, report)
    expected = 'READY_FOR_GPU' if args.preflight_only else 'SUBMITTED'
    report['status'] = expected if all(i['status'] == expected for i in report['jobs']) else 'FAILED'
    c.write_json(report_path, report)
    print(json.dumps(dict(report, submission_report=str(report_path)), ensure_ascii=False), flush=True)
    return int(report['status'] != expected)


if __name__ == '__main__':
    raise SystemExit(main())
