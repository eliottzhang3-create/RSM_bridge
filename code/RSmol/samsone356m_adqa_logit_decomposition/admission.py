"""CPU strict model admission and JSON-stable complete identity."""
import gc
import json
from samsone_stage1 import common,environment
from samsone356m_layer_reversion.admission import verify_identity,IdentityMismatch
from . import arguments,config,inputs


def identity(manifest,model,env):
    value=dict(protocol=config.protocol(),rows=len(manifest['records']),manifest_sha256=manifest['manifest_sha256'],
        model={k:model[k] for k in ('checkpoint_sha256','initial_checkpoint_sha256','state_sha256','tokenizer','text_config','whisper_config','feature_extractor_config')},
        source_sha256=arguments.source_identity(),source_inventory=arguments.source_inventory(),torch_cuda_build=env.get('torch_cuda_build'),
        versions={c['component']:dict(version=c.get('version'),libsndfile=c.get('libsndfile_version')) for c in env['checks']},identity_format='json_roundtrip_v1')
    return json.loads(json.dumps(value,allow_nan=False))


def check(a):
    env=environment.check()
    if env['status']!='ENVIRONMENT_READY':raise ValueError('existing environment failed: '+str(env))
    rows,audit=inputs.data.prepare(a)
    from .runtime import construct
    print(json.dumps(dict(event='LOGIT_ADMISSION',stage='cpu_strict_restore',rows=len(rows))),flush=True)
    engine,model=construct(a,'cpu');descriptions=inputs.describe(engine.instance,rows)
    manifest=inputs.ensure(a,inputs.manifest(a,descriptions,audit));binding=identity(manifest,model,env)
    del engine;gc.collect()
    return dict(status='READY_FOR_GPU',binding=binding,model_audit=model,environment=env),manifest
