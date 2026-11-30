"""Offline acceptance; no production weights, GPU, jobs or dependency installs."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    a=p.parse_args();sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules['code']=m
    original=importlib.util.find_spec
    def find(name,*args,**kwargs):return None if name=='torchaudio.lib._torchaudio' else original(name,*args,**kwargs)
    with patch('importlib.util.find_spec',find):import torchaudio
    import torch, numpy, transformers
    torch.set_num_threads(1)
    start=time.monotonic();suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_samsone_angular.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*list((ROOT/'code/RSmol/samsone_angular').rglob('*.py')),Path(__file__),ROOT/'tests/test_samsone_angular.py',ROOT/'tests/samsone_angular_cpu_worker.py']
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',tests=result.testsRun,
        skipped=len(result.skipped),seconds=time.monotonic()-start,failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone_angular_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    report['validation_runs'].append(run);report.update(latest=run,versions=dict(python=sys.version,torch=torch.__version__,numpy=numpy.__version__,transformers=transformers.__version__),
        production_checkpoint='REMOTE_ONLY_NOT_RUN',cuda5090='NOT_RUN',vc='MOCK_ONLY',syntax_python310_files=len(files),
        fixture_scope='Real CPU BF16 tiny30-layer Llama eager/SDPA/public native prefix; full official tokenizer; synthetic full1000/5000 cohorts. Eight new CPU processes run production worker and real Gloo with explicit model/CUDA fixture, including forward-free resume. Test-only torchaudio extension adapter. No weights/data downloaded or jobs submitted.')
    path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(run));return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
