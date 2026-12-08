"""One complete CPU load and text admission per selected model."""
from samsone_stage1 import environment
from . import runtime


def check(args, catalog):
    env = environment.check()
    if env['status'] != 'ENVIRONMENT_READY':
        raise RuntimeError(f'existing environment not ready: {env}')
    instance, model = runtime.construct(args, device='cpu', dtype='float32')
    text = runtime.audit_inputs(instance, args, catalog)
    del instance
    return dict(status='READY_FOR_GPU', environment=env, model=model, text=text)
