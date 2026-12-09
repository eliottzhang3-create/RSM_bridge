"""Existing model environment plus the CPU plotting dependencies used at completion."""
from samsone_stage1 import environment as original


def check():
    report=original.check()
    try:
        import numpy
        import matplotlib
        matplotlib.use('Agg')
        report.setdefault('checks',[]).extend([
            dict(component='analysis_numpy',version=numpy.__version__,status='PASS'),
            dict(component='analysis_matplotlib',version=matplotlib.__version__,status='PASS')])
    except Exception as exc:
        report.setdefault('checks',[]).append(dict(component='analysis_plotting',status='FAILED',error=repr(exc)))
        report['status']='ENVIRONMENT_FAILED'
    return report
