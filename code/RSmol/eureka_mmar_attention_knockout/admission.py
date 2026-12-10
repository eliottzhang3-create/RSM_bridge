"""CPU admission and exact JSON-stable worker identity; original Eureka only."""
import json
from eureka_audio import common,environment
from . import config,arguments,inputs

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


def identity(a,manifest,model,env):
    value=dict(identity_format='json_roundtrip_v1',protocol=config.protocol(),model='original',task='mmar',workers=1,
        manifest_sha256=manifest['manifest_sha256'],rows=len(manifest['records']),source_sha256=arguments.source_identity(),
        state_sha256=model['state_sha256'],model_small_files=model['small_files'],model_shards=model['shards'],
        text_config=model['text_config'],attention=model['attention'],head_aliases=model['head_aliases'],
        conditions=config.conditions(),torch_cuda_build=env['torch_cuda_build'],versions=env['versions'],libsndfile=env['libsndfile'])
    return json.loads(json.dumps(value,allow_nan=False))


def check(a):
    print(json.dumps(dict(event='EUREKA_KO_ADMISSION',stage='environment_start')),flush=True)
    env=environment.check()
    if env['status']!='ENVIRONMENT_READY': raise ValueError('existing Eureka environment failed')
    print(json.dumps(dict(event='EUREKA_KO_ADMISSION',stage='inputs_start',audio_hash_verification='disabled')),flush=True)
    manifest=inputs.ensure(a)
    from .runtime import construct
    print(json.dumps(dict(event='EUREKA_KO_ADMISSION',stage='model_load_start',rows=len(manifest['records']))),flush=True)
    engine,model=construct(a,'cpu')
    value=identity(a,manifest,model,env)
    del engine
    print(json.dumps(dict(event='EUREKA_KO_ADMISSION',stage='ready')),flush=True)
    return dict(status='READY_FOR_GPU',binding=value,model_audit=model,environment=env),manifest
