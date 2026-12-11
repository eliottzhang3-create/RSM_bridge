"""Offline CPU verification using existing dependencies, no installs or GPU submission."""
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

ROOT = Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--test',action='append',default=[])
    a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
    sys.path[:0]=[str(v.resolve()) for v in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); sys.modules['code']=mod
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda n,*v,**kw:None if n=='torchaudio.lib._torchaudio' else find(n,*v,**kw)):
        import torchaudio
    import torch,transformers,numpy
    torch.set_num_threads(1)
    from samsone356m_s2_option_logitnorm_calibration import contract
    before=contract.source_identity()
    tests=list(ROOT.glob('tests/*samsone356m_option_logitnorm_calibration*.py'))
    def evidence(): return {str(v):hashlib.sha256(v.read_bytes()).hexdigest() for v in tests}
    test_before=evidence(); started=time.monotonic()
    names=a.test or ['test_samsone356m_option_logitnorm_calibration']
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for f in [*contract.PACKAGE.glob('*.py'),*tests]: ast.parse(f.read_text(encoding='utf8'),feature_version=(3,10))
    protected=json.loads((ROOT/'audit_reports/samsone356m_option_logitnorm_calibration_protected.json').read_text(encoding='utf8'))
    changed=[v for v,h in protected['files'].items() if hashlib.sha256((ROOT/v).read_bytes()).hexdigest()!=h]
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and not changed and before==contract.source_identity() and test_before==evidence() else 'FAILED',
        tests=result.testsRun, skipped=len(result.skipped), seconds=time.monotonic()-started,
        source_sha256=contract.source_identity(), source_unchanged=before==contract.source_identity(),
        test_sources_unchanged=test_before==evidence(), protected_files=len(protected['files']),protected_changed=changed,
        selected_tests=names,failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_option_logitnorm_calibration_validation.json'
    report=json.loads(path.read_text(encoding='utf8')) if path.exists() else dict(runs=[])
    report['runs'].append(run); report.update(latest=run,
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,numpy=numpy.__version__),
        production=dict(checkpoint='REMOTE_RELEASED_NOT_RUN',cuda='NOT_RUN',vc='NOT_RUN'),
        limitations='Real tiny32 Llama/full34111 head/native BPE/WAV; encoder/features and sealed1003 metadata/1000 GPU logits explicit fixtures. Existing offline CPU dependencies; torchaudio native-extension ABI adapter only in test process.')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(run),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__': raise SystemExit(main())
