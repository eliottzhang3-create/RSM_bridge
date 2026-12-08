"""Offline CPU acceptance with an explicit test-only local torchaudio ABI adapter."""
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    parser.add_argument('--test',action='append',default=[])
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(p.resolve()) for p in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*a,**kw:None if name=='torchaudio.lib._torchaudio' else original(name,*a,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    names=args.test or ['test_samsone356m_suffix_kv_eval']
    start=time.monotonic()
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    package=ROOT/'code/RSmol/samsone356m_suffix_kv_eval'
    files=[*package.glob('*.py'),ROOT/'tests/test_samsone356m_suffix_kv_eval.py',Path(__file__)]
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-start,selected_tests=names,
        failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files})
    path=ROOT/'audit_reports/samsone356m_suffix_kv_eval_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__,torchaudio=torchaudio.__version__),
        production_checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN',test_only_audio_extension_adapter=True,
        fixtures='Real small native32 Llama, learned schema5/6 recurrence, complete official BPE/full34111 head, real WAV frontend with synthetic features/audio encoder, real54-slot cache and HF generate. Production meta inventory plus real960/15:5 GQA attention/cache. Synthetic four1000 datasets with unchanged official scorers; original-weight admission/environment/seals/vc/conda are explicit fixtures.')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k!='source_sha256'}),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
