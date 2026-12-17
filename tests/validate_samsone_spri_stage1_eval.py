"""Offline CPU validation using existing dependencies; no installs or remote jobs."""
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
    sys.path[:0]=[str(d.resolve()) for d in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules['code']=m
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*x,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    pkg=ROOT/'code/RSmol/samsone_spri_stage1_eval'
    files=[*pkg.glob('*.py'),pkg/'run.sh',ROOT/'code/RSmol/run_samsone_spri_stage1_eval_3090.sh',
           ROOT/'tests/test_samsone_spri_stage1_eval.py',Path(__file__)]
    def sources():return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    before=sources();start=time.monotonic()
    names=a.test or ['test_samsone_spri_stage1_eval']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names))
    for file in files:
        if file.suffix=='.py':ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    after=sources()
    parent=json.loads((pkg/'parent_sources.json').read_text())['protected_sha256']
    protected=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in parent.items())
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and before==after and protected else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-start,selected_tests=names,
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures],
        source_raw_sha256=after,source_unchanged_during_run=before==after,protected_files=len(parent),protected_unchanged=protected)
    path=ROOT/'audit_reports/samsone_spri_stage1_eval_validation.json'
    evidence=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    evidence['validation_runs'].append(run)
    evidence.update(latest=run,versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,
        soundfile=soundfile.__version__,torchaudio=torchaudio.__version__),
        scope='Schema42 final11543 complete model-only restore; native30 L6-25 SPRI4 Top2 query-mask bridge, nonzero experts, eager/SDPA cached vs full, independent dispatch reference, full34111 BPE/WAV/HF greedy EOS100 and cleanup; actual5000 reader/scorer/journal and submissions with explicit model/production-asset/vc fixtures.',
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'))
    path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k!='source_raw_sha256'}),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':
    raise SystemExit(main())
