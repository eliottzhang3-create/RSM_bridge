"""Sequential CPU strict restore of both models, complete native token admission."""
import gc
import json
from samsone_stage1 import common,environment
from samsone356m_layer_reversion.admission import verify_identity,IdentityMismatch
from . import config,arguments,inputs


def model_identity(model):
    return {k:model[k] for k in ('checkpoint_sha256','initial_checkpoint_sha256','state_sha256',
        'tokenizer','text_config','whisper_config','feature_extractor_config')}


def identity(manifest,models,env):
    value=dict(protocol=config.protocol(),conditions=config.conditions(),workers=config.WORLD,
        rows=len(manifest['records']),manifest_sha256=manifest['manifest_sha256'],models={k:model_identity(v) for k,v in models.items()},
        source_sha256=arguments.source_identity(),source_inventory=arguments.source_inventory(),
        torch_cuda_build=env.get('torch_cuda_build'),versions={c['component']:dict(version=c.get('version'),
            libsndfile=c.get('libsndfile_version')) for c in env['checks']},identity_format='json_roundtrip_v1')
    return json.loads(json.dumps(value,allow_nan=False))


def check(a):
    env=environment.check()
    if env['status']!='ENVIRONMENT_READY':raise ValueError('existing environment failed: '+str(env))
    rows,audit=inputs.data.prepare(a);models={};descriptions=None
    from .runtime import construct
    for m in ('full','loop'):
        print(json.dumps(dict(event='TRANSFER_ADMISSION',stage='cpu_model_load',model=m,rows=len(rows))),flush=True)
        engine,models[m]=construct(a,m,'cpu')
        current=inputs.describe(engine.instance,rows)
        if descriptions is not None and descriptions!=current:raise ValueError('Full/Loop native token alignment differs')
        descriptions=current
        del engine;gc.collect()
    # Do not compare architecture-specific text_config between two different trained models.
    for field in ('tokenizer','initial_checkpoint_sha256','whisper_config','feature_extractor_config'):
        if common.sha(models['full'][field])!=common.sha(models['loop'][field]):raise ValueError('frontend asset mismatch: '+field)
    value=inputs.ensure(a,inputs.manifest(a,descriptions,audit))
    return dict(status='READY_FOR_GPU',binding=identity(value,models,env),model_audits=models,environment=env),value
