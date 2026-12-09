"""Existing dependencies only; no install, checkpoint downloads, CUDA or remote jobs."""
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
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/samsone_gate_sweep_mpl')
    sys.path[:0]=[str(v.resolve()) for v in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda n,*x,**kw:None if n=='torchaudio.lib._torchaudio' else find(n,*x,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    from samsone356m_adqa_gate_sweep import config
    before=config.source_inventory();started=time.monotonic()
    names=a.test or ['test_samsone356m_adqa_gate_sweep','test_samsone356m_adqa_gate_sweep_pipeline']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names))
    for path in [*config.PACKAGE.glob('*.py'),*ROOT.glob('tests/*samsone356m_adqa_gate_sweep*.py')]:
        ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    protected=json.loads((ROOT/'audit_reports/samsone356m_adqa_gate_sweep_protected.json').read_text())
    changed=[p for p,h in protected['protected'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and before==config.source_inventory() and not changed else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-started,selected_tests=names,
        source_unchanged_during_run=before==config.source_inventory(),protected_previous_files=len(protected['protected']),
        protected_changed=changed,source_sha256=config.source_identity(),
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_adqa_gate_sweep_validation.json'
    evidence=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    evidence['validation_runs'].append(run);evidence.update(latest=run,
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        limitations='Real small native32/complete BPE+34111head/WAV path; schema2 released-init, fullcohort inference/environment/vc use explicit fixtures. torchaudio ABI shim is test-only.')
    path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(run,ensure_ascii=False),flush=True);return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
