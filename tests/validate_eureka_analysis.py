"""Offline targeted CPU validation using the existing isolated dependency runtime."""
import ast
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
def setup():
    sys.path[:0]=[str(ROOT/'.eureka_test_deps'),str(ROOT/'.hrm_test_runtime/audio_packages'),
                  str(ROOT/'code/RSmol'),str(ROOT/'tests')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*a,**k:None if name=='torchaudio.lib._torchaudio' else original(name,*a,**k)):
        import torchaudio
    import torch
    torch.set_num_threads(1)

def main():
    setup();start=time.monotonic()
    names=sys.argv[1:]
    suite=(unittest.defaultTestLoader.loadTestsFromNames(names) if names else
           unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_eureka_analysis.py'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for name in ('eureka_analysis','eureka_tracing','eureka_angular'):
        for p in (ROOT/'code/RSmol'/name).rglob('*.py'): ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    import torch,transformers
    report=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-start,
        errors=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures],
        versions=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__),
        production_weights='NOT_LOADED',cuda='NOT_RUN',vc='FIXTURE_ONLY',
        fixtures='Real small 28-layer Qwen3 and two-layer Whisper/MoE, full Eureka tokenizer/template, real WAV. '
                 'Distributed CPU extraction uses explicitly synthetic model/GPU admission; torchaudio ABI adapter and absent image/video components are test-only.')
    path=ROOT/'audit_reports/eureka_analysis_validation.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(report,ensure_ascii=False));return int(report['status']!='PASS_LOCAL_CPU')
if __name__=='__main__': raise SystemExit(main())
