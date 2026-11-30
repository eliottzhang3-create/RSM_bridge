"""Offline CPU acceptance of the two-pass evaluation and original regressions."""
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
    p.add_argument('--only-adaptation',action='store_true');a=p.parse_args()
    sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    definition=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    def find(name,*args,**kw):return None if name=='torchaudio.lib._torchaudio' else original(name,*args,**kw)
    with patch('importlib.util.find_spec',find):import torchaudio
    import torch,transformers,soundfile
    start=time.monotonic();suite=unittest.TestSuite()
    patterns=('test_samsone_s2_l11_22x2_eval.py',) if a.only_adaptation else (
        'test_samsone_stage1.py','test_samsone_eval.py','test_samsone_s2_eval.py','test_samsone_s2_l11_22x2_eval.py')
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*(ROOT/'code/RSmol/samsone_s2_l11_22x2_eval').glob('*.py'),ROOT/'tests/test_samsone_s2_l11_22x2_eval.py',Path(__file__)]
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',tests=result.testsRun,
             skipped=len(result.skipped),seconds=time.monotonic()-start,scope='adaptation_only' if a.only_adaptation else 'full_with_previous42',
             failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone_s2_l11_22x2_eval_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
                   torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),production_checkpoint='REMOTE_ONLY_NOT_RUN',
                   cuda='NOT_RUN',vc='MOCK_ONLY',fixtures='Real FP32 width16 native30 Llama/projector/42 executions/two nonconstant learned gate calls, original public API, actual audio decoding and checkpoint serialization. Production576/heads9/KV3 gate short sequences with reduced FFN/vocab. Tiny encoder/features/model tokenizer; full1000 metadata/model admission are explicit fixtures; unchanged original official scorer subprocesses execute.',
                   old_late_eval='Not maintained or executed: its original training packages were moved by a separate user-requested task. This evaluation imports only the current L11-22 two-pass training package.',
                   test_only_audio_extension_adapter=True,syntax_python310_files=len(files))
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(run))
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
