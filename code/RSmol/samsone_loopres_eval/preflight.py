"""Per-model CPU restoration without optimizer, training data or training SHA gates."""
import traceback
from samsone_stage1 import environment


def check(a):
    report=dict(status='FAILED',environment=environment.check(),model=None)
    if report['environment']['status']!='ENVIRONMENT_READY':return report
    try:
        from .runtime import construct
        instance,report['model']=construct(a,device='cpu',dtype='float32')
        del instance
        report['status']='READY_FOR_GPU'
    except Exception as exc:report.update(error=repr(exc),traceback=traceback.format_exc())
    return report
