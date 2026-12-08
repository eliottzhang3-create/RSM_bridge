"""Offline CPU ADQA acceptance using installed packages; torchaudio ABI shim is test-only."""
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
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*a,**kw:None if name=='torchaudio.lib._torchaudio' else original(name,*a,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    pkg=ROOT/'code/RSmol/samsone356m_adqa_eval'
    files=[*pkg.glob('*.py'),ROOT/'tests/test_samsone356m_adqa_eval.py',ROOT/'tests/validate_samsone356m_adqa_real_corpus.py',Path(__file__),ROOT/'code/RSmol/run_samsone356m_adqa_eval_3090.sh',ROOT/'code/RSmol/run_samsone356m_adqa_eval_4090.sh',pkg/'run.sh']
    before_sha={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files}
    names=a.test or ['test_samsone356m_adqa_eval'];start=time.monotonic()
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for file in files:
        if file.suffix=='.py':ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',tests=result.testsRun,
        skipped=len(result.skipped),seconds=time.monotonic()-start,selected_tests=names,
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures],
        source_lf_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files})
    run['source_unchanged_during_run']=before_sha==run['source_lf_sha256']
    if not run['source_unchanged_during_run']:run['status']='FAILED_SOURCE_CHANGED_DURING_RUN'
    path=ROOT/'audit_reports/samsone356m_adqa_eval_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__,torchaudio=torchaudio.__version__),
        production=dict(checkpoints='REMOTE_ONLY_NOT_RUN',dataset='SYNTHETIC_LOCAL3000_NOT_REMOTE_ADQA',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        scope='Real small native32 and learned delta54, official full BPE/34111 head, actual backend schema1/6 serialization and BF16-to-FP32 original restore, real WAV/frontend with synthetic features/encoder, original HF greedy/cache/reference probes. Three3000 synthetic JSONL scoring/resume flows. Production initial admission/environment/vc/conda are fixtures; test-only torchaudio ABI shim; no installs/network.')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k!='source_lf_sha256'}),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
