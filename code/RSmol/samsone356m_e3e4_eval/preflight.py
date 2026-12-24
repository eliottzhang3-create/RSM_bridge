"""One complete CPU model load; selected catalogs checked on that same model."""
from samsone_stage1 import environment
from . import runtime, arguments


def load(args):
    arguments.verify_parents()
    env = environment.check()
    if env['status'] != 'ENVIRONMENT_READY':
        raise RuntimeError(f'existing environment failed functional checks: {env}')
    instance, model = runtime.construct(args, device='cpu', dtype='float32')
    return instance, dict(status='READY_FOR_GPU', environment=env, model=model)
