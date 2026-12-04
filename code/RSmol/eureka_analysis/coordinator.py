"""Compute-node ownership, four-process launch and CPU-only reanalysis."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from eureka_audio import common
from . import arguments, config, inputs, storage

def implementation():
    paths=[]
    for package in ('eureka_audio','eureka_analysis','eureka_tracing','eureka_angular'):
        paths.extend(p for p in (config.ROOT/package).rglob('*') if p.suffix in ('.py','.json','.sh'))
    paths += sorted(config.ROOT.glob('run_eureka_*_4gpu_5090.sh'))
    paths += [config.ROOT/'scripts/evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py']
    return {p.relative_to(config.ROOT).as_posix():common.file_sha(p) for p in sorted(set(paths))}

def model_identity(report): return dict(small_files=report['small_files'],shards=report['shards'])

def identity(a,manifest):
    from importlib.metadata import version
    from eureka_audio import assets
    report=assets.check(a.model_dir,payload_hashes=True)
    return storage.seal(dict(protocol=config.protocol(a.method,a.task),manifest_sha256=manifest['manifest_sha256'],
        manifest_path=str(a.manifest),model_dir=str(a.model_dir),model=model_identity(report),
        implementation=implementation(),versions={n:version(n) for n in
        ('torch','transformers','numpy','tokenizers','soundfile','torchaudio','pyarrow')}))

def launch(a):
    return [sys.executable,'-u','-B','-m','torch.distributed.run','--standalone','--nnodes=1',
        f'--nproc_per_node={config.WORLD}','-m',f'eureka_{a.method}.worker',*arguments.forwarded(a)]

def reanalyze(a):
    """No GPU launch, model construction or source audio access."""
    with storage.output_lock(a.output_dir):
        expected=storage.verify_seal(storage.read_json(a.output_dir/'run_config.json'))
        if expected['protocol']!=config.protocol(a.method,a.task): raise ValueError('saved task/protocol differs')
        if a.method=='angular':
            from eureka_angular.results import analyze
            result=analyze(a.output_dir,a.analysis_dir,a.bootstrap_repeats,a.bootstrap_seed)
        else:
            from eureka_tracing.evaluate import finalize
            result=finalize(a,inputs.validate(storage.read_json(a.output_dir/'input_manifest.json')))
        storage.write_json(a.output_dir/'analysis_report.json',result)
        return result

def main(argv=None):
    a=arguments.parse(argv)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a),launch=launch(a),protocol=config.protocol(a.method,a.task))));return 0
    phase='environment';owned=False;report=dict(status='RUNNING',protocol=config.protocol(a.method,a.task))
    try:
        # CPU checks remain CPU-only even when launched by an allocated container.
        with hidden_cuda():
            from eureka_audio.environment import check
            report['environment']=check()
            phase='inputs';manifest=inputs.ensure(a)
            phase='identity';run_identity=identity(a,manifest)
        with storage.output_lock(a.output_dir):
            storage.claim(a.output_dir,run_identity);owned=True
            storage.write_json(a.output_dir/'input_manifest.json',manifest)
            report['run_sha256']=run_identity['sha256']
            complete=a.output_dir/('raw_complete.json' if a.method=='angular' else 'complete.json')
            if not complete.exists():
                phase='torchrun'
                with (a.output_dir/'torchrun.log').open('ab') as log:
                    log.write(b'\n--- Eureka four 5090 analysis ---\n');log.flush()
                    code=subprocess.run(launch(a),stdout=log,stderr=subprocess.STDOUT,check=False,
                        env={**os.environ,'OMP_NUM_THREADS':'1'}).returncode
                if code: raise RuntimeError(f'torchrun exited {code}; see torchrun.log and ranks/rankXX/error.json')
            phase='merge_and_CPU_analysis'
            if a.method=='angular':
                from eureka_angular import results
                if not complete.exists(): results.merge(a,manifest,run_identity)
                report.update(results.analyze(a.output_dir,a.analysis_dir,a.bootstrap_repeats,a.bootstrap_seed))
            else:
                from eureka_tracing.evaluate import finalize
                report.update(finalize(a,manifest))
            storage.write_json(a.output_dir/'analysis_report.json',report)
    except Exception as exc:
        report.update(status='FAILED',failed_phase=phase,error=repr(exc),traceback=traceback.format_exc())
        if owned:
            storage.write_json(a.output_dir/f'failure_{os.getpid()}.json',report)
            storage.write_json(a.output_dir/'analysis_report.json',report)
        print(json.dumps(report,ensure_ascii=False));return 1
    print(json.dumps(dict(status=report['status'],output_dir=str(a.output_dir)),ensure_ascii=False))
    return int(report['status'] not in ('PASS','PASS_NUMERIC_PLOTS_UNAVAILABLE','SELECTION_ONLY_PASS'))

def hidden_cuda():
    from contextlib import contextmanager
    @contextmanager
    def manager():
        previous=os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES']=''
        try: yield
        finally:
            if previous is None: os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else: os.environ['CUDA_VISIBLE_DEVICES']=previous
    return manager()

if __name__=='__main__': raise SystemExit(main())
