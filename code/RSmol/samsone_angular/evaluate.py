"""Allocated-node owner, torchrun launcher, raw merge, and CPU analysis."""
import json
import os
import subprocess
import sys
import traceback
from samsone_stage1 import common, environment
from . import config, arguments, storage, inputs, results


def implementation():
    paths=[p for p in config.PACKAGE.rglob('*') if p.is_file() and p.suffix in ('.py','.json')]
    for name in ('samsone_analysis/runtime.py','samsone_analysis/inputs.py','samsone_analysis/config.py',
                 'samsone_analysis/device.py','samsone_analysis/storage.py','samsone_eval/storage.py',
                 'mizar_layer_pair_search/audio.py','mizar_layer_pair_search/data.py',
                 'mizar_layer_pair_search/storage.py','mizar_layer_pair_search/config.py'):
        paths.append(config.ROOT/name)
    return dict(analysis={p.relative_to(config.ROOT).as_posix():common.file_sha(p) for p in paths},
                native=common.source_identity())


def identity(a, manifest):
    from importlib.metadata import version
    assets={}
    for reference in (a.text_model_dir,a.whisper_dir):
        path=__import__('pathlib').Path(reference)
        if path.is_dir():assets[str(path)]={p.name:common.file_sha(p) for p in sorted(path.glob('*.json'))}
        else:
            from transformers import AutoConfig, WhisperFeatureExtractor
            assets[str(reference)]=dict(config=common.sha(AutoConfig.from_pretrained(reference,local_files_only=True).to_dict()),
                feature_extractor=common.sha(WhisperFeatureExtractor.from_pretrained(reference,local_files_only=True).to_dict()))
    return storage.seal(dict(protocol=config.protocol(a.task),manifest_sha256=manifest['manifest_sha256'],
        checkpoint_sha256=common.file_sha(a.checkpoint),checkpoint=str(a.checkpoint),assets=assets,
        implementation=implementation(),versions={n:version(n) for n in ('torch','transformers','numpy','soundfile','torchaudio')}))


def launch(a):
    return [sys.executable,'-u','-B','-m','torch.distributed.run','--standalone','--nnodes=1',
            '--nproc_per_node=8','-m','samsone_angular.worker',*arguments.forwarded(a)]


def main(argv=None):
    a=arguments.parse(argv)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a),launch=launch(a),protocol=config.protocol(a.task))));return 0
    phase='environment';owned=False;report=dict(status='RUNNING',schema=config.SCHEMA,protocol=config.protocol(a.task))
    try:
        report['environment']=environment.check()
        if report['environment']['status']!='ENVIRONMENT_READY':raise RuntimeError('functional environment check failed')
        phase='inputs';manifest=inputs.ensure(a)
        phase='identity';run_identity=identity(a,manifest)
        with storage.output_lock(a.output_dir):
            storage.claim(a.output_dir,run_identity);owned=True
            report['run_sha256']=run_identity['sha256'];storage.write_json(a.output_dir/'analysis_report.json',report)
            if (a.output_dir/'raw_complete.json').exists():
                results.load_raw(a.output_dir);report['raw_reused']=True
            else:
                phase='torchrun'
                with (a.output_dir/'torchrun.log').open('ab') as log:
                    log.write(b'\n--- eight 5090 native angular extraction ---\n');log.flush()
                    status=subprocess.run(launch(a),stdout=log,stderr=subprocess.STDOUT,check=False,
                                          env={**os.environ,'OMP_NUM_THREADS':'1'}).returncode
                if status:raise RuntimeError(f'torchrun exited {status}; see torchrun.log and ranks/rankXX/error.json')
                phase='merge';results.merge(a,manifest,run_identity)
            phase='CPU_analysis';report.update(results.analyze(a.output_dir,a.analysis_dir,a.bootstrap_repeats,a.bootstrap_seed))
            report['analysis_dir']=str(a.analysis_dir)
            storage.write_json(a.output_dir/'analysis_report.json',report)
    except Exception as exc:
        report.update(status='FAILED',failed_phase=phase,error=repr(exc),traceback=traceback.format_exc())
        if owned:
            storage.write_json(a.output_dir/f'failure_{os.getpid()}.json',report)
            storage.write_json(a.output_dir/'analysis_report.json',report)
        print(json.dumps(report,ensure_ascii=False));return 1
    print(json.dumps(dict(status=report['status'],output_dir=str(a.output_dir),analysis_dir=str(a.analysis_dir))));return 0


if __name__=='__main__':raise SystemExit(main())
