"""CPU preflight and JSON-stable production identity, separate from statistical settings."""
import importlib
import json
from samsone_stage1 import common, environment
from . import arguments, config, prepare


def log(stage, **kw):
    print(json.dumps(dict(event='SPECIALIST', stage=stage, **kw)), flush=True)


def check_environment():
    report = environment.check()
    for name in ('matplotlib',):
        module = importlib.import_module(name)
        report['checks'].append(dict(component=name, version=module.__version__, status='PASS'))
    if report['status'] != 'ENVIRONMENT_READY':
        raise ValueError('existing environment check failed: '+str(report))
    return report


def identity(manifest, model, env):
    value = dict(protocol=config.protocol(), manifest_sha256=manifest['sha256'],
                 source_sha256=arguments.source_identity(), rows=len(manifest['records']),
                 checkpoint_sha256=model['checkpoint_sha256'],
                 text_config=model['text_config'], whisper_config=model['whisper_config'],
                 feature_extractor_config=model['feature_extractor_config'],
                 tokenizer=model['tokenizer'], destination_dtype=model['destination_dtype'],
                 torch_cuda_build=env.get('torch_cuda_build'),
                 versions={r['component']: dict(version=r.get('version'), libsndfile=r.get('libsndfile_version'))
                           for r in env['checks']})
    return json.loads(json.dumps(value, allow_nan=False))


def check(a):
    log('environment_start')
    env = check_environment()
    log('inputs_start', audio_hash_verification='disabled')
    manifest = prepare.ensure(a)
    log('cpu_model_load_start', rows=len(manifest['records']))
    from .runtime import construct
    runtime, model = construct(a, device='cpu')
    binding = identity(manifest, model, env)
    del runtime
    log('cpu_ready')
    return dict(status='READY_FOR_GPU', binding=binding, model_audit=model, environment=env), manifest
