"""Offline analysis acceptance including existing native-runtime and eval regressions."""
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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dependency-dir',type=Path,action='append',default=[]);a=p.parse_args()
    sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    definition=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    def find(name,*args,**kw):return None if name=='torchaudio.lib._torchaudio' else original(name,*args,**kw)
    with patch('importlib.util.find_spec',find):import torchaudio
    import torch,transformers,soundfile
    start=time.monotonic();suite=unittest.TestSuite()
    for pattern in ('test_samsone_stage1.py','test_samsone_eval.py','test_samsone_analysis.py'):
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*(ROOT/'code/RSmol/samsone_analysis').glob('*.py'),ROOT/'tests/test_samsone_analysis.py',ROOT/'tests/samsone_analysis_cpu_worker.py',Path(__file__)]
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',tests=result.testsRun,
             skipped=len(result.skipped),seconds=time.monotonic()-start,failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone_analysis_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run,versions=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
                   torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),
                   production_checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',vc='MOCK_ONLY',
                   fixtures='Real CPU BF16 30-block width16 Llama eager/SDPA with original AudioLM/projector/prefix/public API; tiny encoder/features/tokenizer in model tests. Real full official tokenizer in cohort tests. Full1000 counts/group records are synthetic. Eight fresh CPU processes execute production worker loops and real Gloo collectives with explicit model/CUDA fixtures. Windows launch uses rank env directly because elastic TCPStore lacks libuv; production Linux torchrun remains unchanged. Eight-GPU execution requires remote validation.',
                   intermediate_followup='An initial eight-process test invocation failed in Windows torchrun elastic rendezvous before worker startup: Torch built without libuv. Audit writer also needed explicit UTF-8 when reading prior Chinese failure text. Both test harness issues were corrected; production code unchanged by these corrections.',
                   matplotlib='not installed locally; numeric preservation and UNAVAILABLE reporting exercised, actual matplotlib figures require environment with matplotlib',
                   test_only_audio_extension_adapter=True,syntax_python310_files=len(files))
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(run))
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
