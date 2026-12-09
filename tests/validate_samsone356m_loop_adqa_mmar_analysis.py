"""Offline CPU evidence; uses existing environment only, no downloads or GPU."""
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

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--test',action='append',default=[])
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/samsone_loopdiag_mpl')
    sys.path[:0]=[str(d.resolve()) for d in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*x,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    pkg=ROOT/'code/RSmol/samsone356m_loop_adqa_mmar_analysis'
    files=[*pkg.glob('*.py'),pkg/'run.sh',ROOT/'code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh',
           ROOT/'tests/test_samsone356m_loop_adqa_mmar_analysis.py',ROOT/'tests/test_samsone356m_loop_adqa_mmar_pipeline.py',
           ROOT/'tests/validate_samsone356m_loop_adqa_mmar_real_inputs.py',ROOT/'tests/test_samsone356m_loop_native_reuse_fix.py',
           pkg/'legacy_source_v1.json',Path(__file__)]
    def sources():return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    before=sources();start=time.monotonic()
    names=a.test or ['test_samsone356m_loop_adqa_mmar_analysis','test_samsone356m_loop_adqa_mmar_pipeline','test_samsone356m_loop_native_reuse_fix']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names))
    for f in files:
        if f.suffix=='.py':ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    after=sources()
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and before==after else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-start,selected_tests=names,
        source_raw_sha256=after,source_unchanged_during_run=before==after,
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_loop_adqa_mmar_analysis_validation.json'
    evidence=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    evidence['validation_runs'].append(run)
    evidence.update(latest=run,versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,
        soundfile=soundfile.__version__,torchaudio=torchaudio.__version__),
        scope='Actual small native32/56 trained-gate decoder, complete BPE/34111 head, real WAV frontend, independent native-coda references; synthetic complete3000/1000 pipeline, model/GPU/vc admission fixtures.',
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'))
    path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k!='source_raw_sha256'}),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
