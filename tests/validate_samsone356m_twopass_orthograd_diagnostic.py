"""Use installed dependencies only; report CPU fixtures separately from production."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--test',action='append',default=[])
    p.add_argument('--ddp-worker',type=int)
    p.add_argument('--ddp-root',type=Path)
    args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
    paths=[str(v.resolve()) for v in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    sys.path[:0]=paths;os.environ['PYTHONPATH']=os.pathsep.join(paths)
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*a,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*a,**kw)):
        import torchaudio
    import torch,transformers
    torch.set_num_threads(1)
    from samsone356m_s2_twopass_option_orthograd_diagnostic import protocol
    if args.ddp_worker is not None:
        from test_samsone356m_twopass_orthograd_diagnostic import run_ddp_worker
        return run_ddp_worker(args.ddp_worker,args.ddp_root)
    before=protocol.code_identity()
    from samsone356m_option_norm_diagnostic import protocol as old_protocol
    old_before=old_protocol.code_identity()
    start=time.monotonic();names=args.test or ['test_samsone356m_twopass_orthograd_diagnostic']
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    protected=json.loads((ROOT/'audit_reports/samsone356m_twopass_orthograd_diagnostic_protected.json').read_text(encoding='utf8'))
    changed=[name for name,sha in protected['files'].items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    for path in [*protocol.PACKAGE.glob('*.py'),Path(__file__),ROOT/'tests/test_samsone356m_twopass_orthograd_diagnostic.py']:
        ast.parse(path.read_text(encoding='utf8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and not changed
        and before==protocol.code_identity() and old_before==old_protocol.code_identity() else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-start,selected_tests=names,
        source_sha256=protocol.code_identity(),source_unchanged=before==protocol.code_identity(),
        old_diagnostic_identity=old_protocol.code_identity(),old_diagnostic_identity_unchanged=old_before==old_protocol.code_identity(),
        protected_files=len(protected['files']),protected_changed=changed,
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_twopass_orthograd_diagnostic_validation.json'
    report=json.loads(path.read_text(encoding='utf8')) if path.exists() else dict(runs=[])
    report['runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__),
        limitations='Real tiny native32/34111head/BPE/Orthograd/autograd/AdamW and2OSprocess Gloo.1000step trainer uses explicit tiny parameter fixture.Production weights/data/CUDA/NCCL/3090/vc not run.Test-only torchaudio ABI adapter.')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(run),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
