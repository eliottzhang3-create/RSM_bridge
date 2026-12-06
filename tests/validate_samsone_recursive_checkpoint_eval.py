"""Offline CPU validation, with explicit test-only local torchaudio ABI shim."""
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--only-adaptation',action='store_true')
    p.add_argument('--test-filter',help='Optional unittest name substring for focused checks.')
    p.add_argument('--pattern',default='test_samsone_recursive_checkpoint_eval.py')
    a=p.parse_args();sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    definition=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    def find(name,*args,**kw):return None if name=='torchaudio.lib._torchaudio' else original(name,*args,**kw)
    with patch('importlib.util.find_spec',find):import torchaudio
    import torch,transformers,soundfile
    start=time.monotonic();suite=unittest.TestSuite()
    if a.test_filter:unittest.defaultTestLoader.testNamePatterns=['*'+a.test_filter+'*']
    patterns=(a.pattern,) if a.only_adaptation else ('test_samsone_stage1.py','test_samsone_eval.py','test_samsone356m_eval.py',a.pattern)
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*(ROOT/'code/RSmol/samsone356m_loopedqwen_eval').glob('*.py'),*(ROOT/'code/RSmol/samsone134m_cot3_eval').glob('*.py'),ROOT/'tests/test_samsone_recursive_checkpoint_eval.py',Path(__file__)]
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',tests=result.testsRun,
             skipped=len(result.skipped),seconds=time.monotonic()-start,patterns=patterns,test_filter=a.test_filter,
             failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone_recursive_checkpoint_eval_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
                   torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),production_checkpoint='REMOTE_ONLY_NOT_RUN',
                   cuda='NOT_RUN',vc='MOCK_ONLY',test_only_audio_extension_adapter=True,
                   fixtures='Real small native32/30 Llama, learned LoopQwen56-slot and CoT75-slot recursion, original HF generation, complete official tokenizer; tiny frontend/encoder. Actual schema4 payload serialization, production meta inventories, four1000 synthetic benchmark inputs and unchanged official scorers. Initial model admission, data seals, vc are fixtures; no production GPU claims.',
                   syntax_python310_files=len(files))
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(run))
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
