"""Offline verification with existing dependencies; never submit or install."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    parser.add_argument('--test', action='append', default=[])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    paths = [str(p.resolve()) for p in args.dependency_dir] + [str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    sys.path[:0] = paths
    os.environ['PYTHONPATH'] = os.pathsep.join(paths)
    spec = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); sys.modules['code'] = module
    find = importlib.util.find_spec
    with patch('importlib.util.find_spec', lambda name, *a, **kw: None if name=='torchaudio.lib._torchaudio' else find(name, *a, **kw)):
        import torchaudio
    import torch, transformers, numpy
    torch.set_num_threads(1)
    from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import contract
    before = contract.code_identity()
    tests = list((ROOT/'tests').glob('*samsone356m_l14_28_delta_logitnorm*.py'))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    test_before = {p.name: sha(p) for p in tests}
    start = time.monotonic()
    names = args.test or ['test_samsone356m_l14_28_delta_logitnorm']
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    protected = json.loads((ROOT/'audit_reports/samsone356m_l14_28_delta_logitnorm_protected.json').read_text(encoding='utf8'))
    changed = [p for p, value in protected['files'].items() if sha(ROOT/p) != value]
    for p in [*contract.PACKAGE.glob('*.py'), *tests]:
        ast.parse(p.read_text(encoding='utf8'), feature_version=(3, 10))
    run = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and not changed
        and before==contract.code_identity() and test_before=={p.name:sha(p) for p in tests} else 'FAILED',
        tests=result.testsRun, skipped=len(result.skipped), seconds=time.monotonic()-start,
        source_sha256=contract.code_identity(), source_unchanged=before==contract.code_identity(),
        protected_files=len(protected['files']), protected_changed=changed, selected_tests=names,
        failures=[dict(test=str(t), traceback=v) for t, v in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_l14_28_delta_logitnorm_validation.json'
    report=json.loads(path.read_text(encoding='utf8')) if path.exists() else dict(runs=[])
    report['runs'].append(run)
    report.update(latest=run, versions=dict(python=sys.version, torch=str(torch.__version__),
        transformers=transformers.__version__, numpy=numpy.__version__), recipe=contract.RECIPE,
        production=dict(checkpoint='REMOTE_NOT_LOADED',dataset='REMOTE_NOT_ACCESSED',cuda='NOT_RUN',vc='NOT_SUBMITTED'),
        limitations='Real tiny32 LM,34111 head,BPE,WAV,autograd,L14..28 fulltrain delta reentry gates-1/-2/LoRA8alpha16/globalclip1,AdamW,Gloo; tiny audio encoder/features and metadata/job interfaces are explicit fixtures. Test-only torchaudio ABI adapter.')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(run),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__': raise SystemExit(main())
