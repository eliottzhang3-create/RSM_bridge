"""Full CPU admission, reused on allocated nodes and checked in every worker."""
from samsone_stage1 import common, environment
from samsone_eval import data, scoring
from samsone356m_s2_eval import comparison
from . import arguments, config


def prepare(a):
    env = environment.check()
    if env['status'] != 'ENVIRONMENT_READY':
        raise RuntimeError('existing environment failed functional checks: '+str(env))
    records, audit, catalog = data.prepare(a)
    key = scoring.prediction_key(a.evaluation_script)
    reference = comparison.check(a, catalog, key)
    return records, audit, catalog, key, env, reference


def identity(a, model, prepared):
    records, audit, catalog, key, env, reference = prepared
    return dict(protocol=config.protocol(), target=a.target, conditions=config.conditions(a.target),
                checkpoint_sha256=model['checkpoint_sha256'],
                initial_checkpoint_sha256=model['initial_checkpoint_sha256'],
                layer_bank=model['layer_bank'], source_sha256=arguments.source_identity(),
                metadata_sha256=common.file_sha(a.metadata_json),
                scorer_sha256=common.file_sha(a.evaluation_script), prediction_key=key,
                input_catalog_sha256=common.sha(catalog), tokenizer=model['tokenizer'],
                text_config=model['text_config'], whisper_config=model['whisper_config'],
                feature_extractor_config=model['feature_extractor_config'],
                versions={c['component']: dict(version=c.get('version'), libsndfile=c.get('libsndfile_version'))
                          for c in env.get('checks', [])}, torch_cuda_build=env.get('torch_cuda_build'))


def check(a):
    from .runtime import construct
    prepared = prepare(a)
    instance, model, bank = construct(a)
    binding = identity(a, model, prepared)
    del bank, instance
    return dict(status='READY_FOR_GPU', binding=binding, model_audit=model,
                comparison=prepared[-1]), prepared
