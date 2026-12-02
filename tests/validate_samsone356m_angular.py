"""Offline acceptance with existing native stage-one regressions; never claims GPU PASS."""
import argparse
import ast
import hashlib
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    parser.add_argument('--only',action='append',default=[])
    a=parser.parse_args()
    sys.path[:0]=[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    sys.path.extend(str(p.resolve()) for p in a.dependency_dir)
    definition=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    def find(name,*args,**kwargs):return None if name=='torchaudio.lib._torchaudio' else original(name,*args,**kwargs)
    with patch('importlib.util.find_spec',find):import torchaudio
    import torch,transformers,soundfile,matplotlib
    started=time.monotonic();suite=unittest.TestSuite()
    if a.only:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromNames(a.only))
    else:
        for pattern in ('test_samsone_stage1.py','test_samsone_angular.py','test_samsone356m_angular.py'):
            suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*(ROOT/'code/RSmol/samsone356m_angular').glob('*.py'),ROOT/'tests/test_samsone356m_angular.py',ROOT/'tests/samsone356m_angular_cpu_worker.py',Path(__file__)]
    for path in files:ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    parents=json.loads((ROOT/'code/RSmol/samsone356m_angular/parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[name for name,wanted in parents.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=wanted]
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and not changed else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-started,scope=a.only or ['full_acceptance'],
        failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures],changed_parent_sources=changed)
    path=ROOT/'audit_reports/samsone356m_angular_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
        torchaudio=torchaudio.__version__,soundfile=soundfile.__version__,matplotlib=matplotlib.__version__),
        syntax_python310_files=len(files),parent_sources_verified=len(parents),
        tested_source_identity={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        production_checkpoint='REMOTE_ONLY_NOT_LOADED',cuda='NOT_RUN',vc='INTERFACE_FIXTURE_ONLY',
        fixtures='Real BF16 32-layer small Llama eager/SDPA with native AudioLM/projector/public prefix; raw33-boundary capture before final norm; real 960-wide GQA 15:5 short decoder and complete 32-layer production config on meta. Tiny encoder/features/tokenizer only in numerical model fixtures. Real official full tokenizer and frontend regressions. Four fresh CPU Gloo processes execute production angular full5000 with explicit model/CUDA fixtures, interruption and resume. No production checkpoint or CUDA forward.',
        test_only_audio_extension_adapter=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(run));return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
