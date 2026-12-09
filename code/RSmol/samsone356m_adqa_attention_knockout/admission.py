"""CPU model admission and JSON-stable per-worker identity, without GPU allocation."""
import json
from samsone_stage1 import common, environment
from samsone356m_layer_reversion.admission import verify_identity, IdentityMismatch
from . import config,arguments,inputs


def identity(a,manifest,model,env):
    value=dict(protocol=config.protocol(a.window_width),model=a.model,task=a.task,intervention=a.intervention,workers=config.WORLD,
               identity_format='json_roundtrip_v1',manifest_sha256=manifest['manifest_sha256'],
               rows=len(manifest['records']),source_sha256=arguments.source_identity(),
               checkpoint_sha256=model['checkpoint_sha256'],initial_checkpoint_sha256=model['initial_checkpoint_sha256'],
               state_sha256=model['state_sha256'],tokenizer=model['tokenizer'],text_config=model['text_config'],
               whisper_config=model['whisper_config'],feature_extractor_config=model['feature_extractor_config'],
               conditions=config.conditions(a.window_width,a.intervention),torch_cuda_build=env.get('torch_cuda_build'),
               versions={c['component']:dict(version=c.get('version'),libsndfile=c.get('libsndfile_version')) for c in env['checks']})
    return json.loads(json.dumps(value,allow_nan=False))


def check(a):
    print(json.dumps(dict(event='KNOCKOUT_ADMISSION',stage='environment_start',model=a.model,task=a.task)),flush=True)
    env=environment.check()
    if env['status']!='ENVIRONMENT_READY':raise ValueError('existing environment failed: '+str(env))
    # Fail before allocating a GPU job if its required plotting imports are absent.
    import numpy
    from matplotlib.figure import Figure
    print(json.dumps(dict(event='KNOCKOUT_ADMISSION',stage='inputs_start',audio_hash_verification='disabled')),flush=True)
    manifest=inputs.ensure(a)
    from .runtime import construct
    print(json.dumps(dict(event='KNOCKOUT_ADMISSION',stage='model_load_start',model=a.model,rows=len(manifest['records']))),flush=True)
    runtime,model=construct(a,'cpu')
    print(json.dumps(dict(event='KNOCKOUT_ADMISSION',stage='model_load_done',model=a.model)),flush=True)
    value=identity(a,manifest,model,env)
    del runtime
    print(json.dumps(dict(event='KNOCKOUT_ADMISSION',stage='ready',model=a.model,task=a.task)),flush=True)
    return dict(status='READY_FOR_GPU',binding=value,model_audit=model,environment=env),manifest
