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
    p.add_argument('--pattern',default='test_samsone356m_s2_concat_gate_eval.py')
    a=p.parse_args();sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    definition=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    def find(name,*args,**kw):return None if name=='torchaudio.lib._torchaudio' else original(name,*args,**kw)
    with patch('importlib.util.find_spec',find):import torchaudio
    import torch,transformers,soundfile
    start=time.monotonic();suite=unittest.TestSuite()
    patterns=(a.pattern,) if a.only_adaptation else ('test_samsone_stage1.py','test_samsone_eval.py','test_samsone356m_eval.py',a.pattern)
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*(ROOT/'code/RSmol/samsone356m_s2_concat_gate_eval').glob('*.py'),ROOT/'tests/test_samsone356m_s2_concat_gate_eval.py',Path(__file__)]
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',tests=result.testsRun,
             skipped=len(result.skipped),seconds=time.monotonic()-start,patterns=patterns,
             failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_s2_concat_gate_eval_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
                   torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),production_checkpoint='REMOTE_ONLY_NOT_RUN',
                   cuda='NOT_RUN',vc='MOCK_ONLY',test_only_audio_extension_adapter=True,
                   fixtures='Real small native32 Llama/56 logical KV slots/shared nonconstant learned gate and original HF generation; real complete tokenizer plus tiny frontend/encoder. Production960 meta inventory and actual960 FP32 gate math. Actual schema2 payload serialization, two full1000 synthetic benchmark inputs and unchanged official scoring subprocesses. Initial model admission, data seals and vc are explicit fixtures.',
                   syntax_python310_files=len(files))
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(run))
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
