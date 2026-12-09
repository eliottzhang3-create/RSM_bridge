"""Offline acceptance tests using existing dependencies; no CUDA or remote jobs."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time
import unittest
from validate_samsone356m_layer_reversion import bootstrap

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--test',help='Optional dotted test name; full suite is default')
    a=p.parse_args();bootstrap(a.dependency_dir)
    os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']='1'
    import torch,transformers
    from samsone356m_adqa_attention_knockout import config
    from samsone356m_adqa_attention_knockout.arguments import source_identity
    source_before=source_identity()
    torch.set_num_threads(1)
    started=time.monotonic()
    suite=unittest.defaultTestLoader.loadTestsFromName(a.test) if a.test else unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_samsone356m_adqa_attention_knockout.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*(ROOT/'code/RSmol/samsone356m_adqa_attention_knockout').glob('*.py'),Path(__file__),
           ROOT/'tests/test_samsone356m_adqa_attention_knockout.py',ROOT/'tests/samsone356m_adqa_attention_knockout_fixture.py']
    for f in files:ast.parse(f.read_text(encoding='utf-8'),filename=str(f),feature_version=(3,10))
    source_after=source_identity()
    report=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and source_before==source_after else 'FAILED',
                tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
                python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
                seconds=time.monotonic()-started,python310_syntax=len(files),execution_workers=config.WORLD,
                limitations='Real tiny native32 mask/FP32/strict checkpoint and full tokenizer; real ADQA metadata/tokenizer plus synthetic worker rows; model/GPU/production admission/vc process fixtures. No production checkpoint/CUDA/accuracy.',
                test_only_torchaudio_abi_adapter=True,full_suite=a.test is None,
                source_sha256=source_before,source_unchanged=source_before==source_after)
    path=ROOT/'audit_reports/samsone356m_adqa_attention_knockout_validation.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'));report['history']=old.pop('history',[])+[old]
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(report))
    return int(report['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
