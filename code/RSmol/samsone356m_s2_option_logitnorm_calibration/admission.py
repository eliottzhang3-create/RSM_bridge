"""Read-only CPU model/data admission, JSON-stable binding, then release the model."""
import gc
import json
from . import contract, inputs, io


def identity(manifest, model, environment, a):
    return io.stable(dict(protocol=contract.protocol(), manifest_sha256=manifest['seal_sha256'],
        source_sha256=contract.source_identity(), source_inventory=contract.source_inventory(),
        paths={k: io.canonical_path(getattr(a, k)) for k in ('checkpoint', 'data_dir', 'text_model_dir', 'whisper_dir')},
        model={k: model[k] for k in ('checkpoint_sha256', 'state_sha256', 'tokenizer', 'text_config',
            'whisper_config', 'feature_extractor_config', 'trained_gate_loaded', 'training_checkpoint_loaded')},
        versions={c['component']: dict(version=c.get('version'), libsndfile=c.get('libsndfile_version'))
                  for c in environment['checks']}, torch_cuda_build=environment.get('torch_cuda_build'),
        identity_format='complete_json_roundtrip_v1'))


def compare(expected, actual):
    if io.stable(expected) != io.stable(actual):
        differing = [k for k in sorted(set(expected) | set(actual)) if expected.get(k) != actual.get(k)]
        raise ValueError('CPU/worker identity differs in: ' + ', '.join(differing))


def check(a):
    from samsone_stage1 import environment
    from .runtime import construct
    print(json.dumps(dict(event='CALIBRATION_ADMISSION', stage='existing_environment')), flush=True)
    env = environment.check()
    if env['status'] != 'ENVIRONMENT_READY':
        raise ValueError('existing environment failed; nothing installed: ' + str(env))
    print(json.dumps(dict(event='CALIBRATION_ADMISSION', stage='released_checkpoint_cpu_strict_load')), flush=True)
    engine, model = construct(a, 'cpu')
    try:
        manifest = inputs.prepare(a, engine.instance)
        binding = identity(manifest, model, env, a)
        inputs.verify_sources(manifest)
    finally:
        del engine
        gc.collect()
    print(json.dumps(dict(event='CALIBRATION_CPU_READY', samples=contract.SAMPLES, model_released=True)), flush=True)
    return dict(status='READY_FOR_GPU', binding=binding, model_audit=model, environment=env), manifest
