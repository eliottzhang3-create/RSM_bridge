"""Full CPU admission, reused on allocated nodes and checked in every worker."""
import json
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
    binding = dict(identity_format='json_roundtrip_v1',
                protocol=config.protocol(), target=a.target, conditions=config.conditions(a.target),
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
    # Config.to_dict() retains integer keys (notably id2label). run_config.json
    # converts them to strings. Compare the SAME JSON representation on both
    # sides, retaining every field/value rather than excluding config checks.
    return json.loads(json.dumps(binding, ensure_ascii=False, allow_nan=False))


def identity_differences(expected, actual, path=''):
    """Exact JSON-pointer leaf differences; missing and null remain distinct."""
    if type(expected) is not type(actual):
        return [dict(path=path or '/', expected=expected, actual=actual,
                     expected_type=type(expected).__name__, actual_type=type(actual).__name__)]
    if isinstance(expected, dict):
        differences = []
        for key in sorted(set(expected) | set(actual)):
            location = path+'/'+str(key).replace('~', '~0').replace('/', '~1')
            if key not in expected or key not in actual:
                differences.append(dict(path=location, expected_present=key in expected,
                                        actual_present=key in actual,
                                        expected=expected.get(key), actual=actual.get(key)))
            else:
                differences.extend(identity_differences(expected[key], actual[key], location))
        return differences
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return [dict(path=path, expected_length=len(expected), actual_length=len(actual))]
        return [difference for i, (left, right) in enumerate(zip(expected, actual))
                for difference in identity_differences(left, right, path+'/'+str(i))]
    return [] if expected == actual else [dict(path=path or '/', expected=expected, actual=actual)]


class IdentityMismatch(ValueError):
    def __init__(self, differences):
        self.differences = differences
        super().__init__('worker identity differs from coordinator at: '+
                         ', '.join(d['path'] for d in differences[:8]))


def verify_identity(expected, actual):
    differences = identity_differences(expected, actual)
    if differences:
        raise IdentityMismatch(differences)


def check(a):
    from .runtime import construct
    prepared = prepare(a)
    instance, model, bank = construct(a)
    binding = identity(a, model, prepared)
    del bank, instance
    return dict(status='READY_FOR_GPU', binding=binding, model_audit=model,
                comparison=prepared[-1]), prepared
