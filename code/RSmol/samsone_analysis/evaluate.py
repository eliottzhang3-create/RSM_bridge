"""Allocated-node coordinator: freeze inputs, own outputs, torchrun, merge, plot."""
import os
from pathlib import Path
import subprocess
import sys
import traceback
from samsone_stage1 import common,environment
from . import arguments,config,storage,inputs,results


def implementation():
    paths=[*config.PACKAGE.glob('*.py'),config.PACKAGE/'mmau_mapping.json']
    # Actual transitive numerical/read/serialization helpers, not training-source gates.
    for name in ('samsone_eval/storage.py','mizar_layer_pair_search/audio.py','mizar_layer_pair_search/data.py',
                 'mizar_layer_pair_search/storage.py'):
        paths.append(config.ROOT/name)
    return dict(analysis={p.relative_to(config.ROOT).as_posix():common.file_sha(p) for p in paths},
                native=common.source_identity())


def identity(a,manifest):
    from importlib.metadata import version
    assets={}
    for reference in (a.text_model_dir,a.whisper_dir):
        path=Path(reference)
        if path.is_dir():
            assets[str(path)]={p.name:common.file_sha(p) for p in sorted(path.glob('*.json'))}
        else:
            from transformers import AutoConfig,WhisperFeatureExtractor
            assets[str(reference)]=dict(config=common.sha(AutoConfig.from_pretrained(reference,local_files_only=True).to_dict()),
                                       feature_extractor=common.sha(WhisperFeatureExtractor.from_pretrained(reference,local_files_only=True).to_dict()))
    return storage.seal(dict(protocol=config.protocol(a.method,a.task),manifest_sha256=manifest['manifest_sha256'],
                             checkpoint_sha256=common.file_sha(a.checkpoint),checkpoint=str(a.checkpoint),
                             text_model_dir=a.text_model_dir,whisper_dir=a.whisper_dir,assets=assets,implementation=implementation(),
                             permutation_repeats=a.permutation_repeats,
                             versions={n:version(n) for n in ('torch','transformers','numpy','soundfile','torchaudio')}))


def launch(a):
    return [sys.executable,'-u','-B','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=8',
            '-m','samsone_analysis.worker',*arguments.forwarded(a)]


def parts(a,name,manifest,expected):
    from .worker import journal
    identity_value=storage.read_json(a.output_dir/'run_config.json')
    result=[]
    for rank in range(8):
        order=manifest['shuffle_order'] if name=='screening' else list(expected)
        rows,_=journal(a.output_dir/'ranks'/f'rank{rank:02d}'/f'{name}.jsonl',identity_value,manifest['records'],set(order[rank::8]))
        result.append(rows)
    return results.merge(result,expected)


def finalize(a,manifest):
    if a.method=='cka':return results.cka(a.output_dir,manifest,parts(a,'cka',manifest,range(100)),a.permutation_repeats,
                                          run_sha256=storage.read_json(a.output_dir/'run_config.json')['sha256'])
    if a.method in ('ablation','triplet'):
        rows={config.condition_name(drop):parts(a,config.condition_name(drop),manifest,range(1000)) for drop in config.conditions(a.method)}
        for name,items in rows.items():
            if any(r['condition']!=name for r in items):raise ValueError('condition journal mismatch')
        return results.ablation(a.output_dir,manifest,rows)
    screening=parts(a,'screening',manifest,range(len(manifest['records'])))
    selection=results.select(manifest,screening)
    if selection!=storage.read_json(a.output_dir/'selection.json'):raise ValueError('global selection differs')
    if selection['status']!='SELECTED':return dict(status=selection['status'],selection=selection)
    if a.stage=='select':return dict(status='SELECTION_ONLY_PASS',selection=selection)
    chosen=selection['selected_indices']
    layers={l:parts(a,f'patch_{l:02d}',manifest,chosen) for l in range(1,31)}
    for layer,rows in layers.items():
        if any(r['layer']!=layer or r['selection_sha256']!=selection['sha256'] for r in rows):raise ValueError('patch layer/selection mismatch')
    return results.tracing(a.output_dir,manifest,selection,screening,layers)


def main(argv=None):
    a=arguments.parse(argv)
    if a.check_args:
        print(__import__('json').dumps(dict(arguments=common.printable(a),launch=launch(a),protocol=config.protocol(a.method,a.task))));return 0
    phase='environment';report=dict(status='RUNNING',protocol=config.protocol(a.method,a.task));owned=False
    try:
        report['environment']=environment.check()
        if report['environment']['status']!='ENVIRONMENT_READY':raise RuntimeError('functional environment check failed')
        phase='inputs';manifest=inputs.ensure(a)
        phase='identity';run_identity=identity(a,manifest)
        with storage.output_lock(a.output_dir):
            storage.claim(a.output_dir,run_identity)
            owned=True
            report['run_sha256']=run_identity['sha256'];storage.write_json(a.output_dir/'analysis_report.json',report)
            phase='torchrun'
            with (a.output_dir/'torchrun.log').open('ab') as log:
                log.write(b'\n--- allocated eight GPU analysis invocation ---\n');log.flush()
                status=subprocess.run(launch(a),stdout=log,stderr=subprocess.STDOUT,check=False,env={**os.environ,'OMP_NUM_THREADS':'1'}).returncode
            if status:raise RuntimeError(f'torchrun exited {status}; see torchrun.log and ranks/rankXX/error.json')
            phase='merge';report.update(finalize(a,manifest))
            phase='plot'
            from .plot import render
            report['plots']=render(a.output_dir,a.method)
            storage.write_json(a.output_dir/'analysis_report.json',report)
    except Exception as exc:
        report.update(status='FAILED',failed_phase=phase,error=repr(exc),traceback=traceback.format_exc())
        # Never write into an output directory which failed ownership/locking.
        if owned:
            storage.write_json(a.output_dir/f'failure_{os.getpid()}.json',report)
            storage.write_json(a.output_dir/'analysis_report.json',report)
        print(__import__('json').dumps(report,ensure_ascii=False));return 1
    print(__import__('json').dumps(dict(status=report['status'],output_dir=str(a.output_dir)),ensure_ascii=False))
    return int(report['status'] not in ('PASS','SELECTION_ONLY_PASS','NO_QUALIFYING'))


if __name__=='__main__':raise SystemExit(main())
