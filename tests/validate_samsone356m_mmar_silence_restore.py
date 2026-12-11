"""Run meaningful offline CPU tests with existing local dependencies; never installs or submits."""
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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dependency-dir',type=Path,action='append',default=[]);p.add_argument('--test',action='append',default=[])
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/samsone_mmar_restore_mpl')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    sys.path[:0]=[str(v.resolve()) for v in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);sys.modules['code']=mod
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda n,*x,**kw:None if n=='torchaudio.lib._torchaudio' else find(n,*x,**kw)):
        import torchaudio
    import torch,transformers
    torch.set_num_threads(1)
    from samsone356m_mmar_silence_restore import arguments,config
    evidence_files=sorted(ROOT.glob('tests/*samsone356m_mmar_silence_restore*.py'))
    def evidence():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence_files}
    before=arguments.source_identity();tests_before=evidence();start=time.monotonic()
    names=a.test or ['test_samsone356m_mmar_silence_restore','test_samsone356m_mmar_silence_restore_pipeline']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names))
    for f in [*config.PACKAGE.glob('*.py'),*evidence_files]:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    protected=json.loads((ROOT/'audit_reports/samsone356m_mmar_silence_restore_protected.json').read_text(encoding='utf-8'))
    changed=[p for p,h in protected['files'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    run=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and before==arguments.source_identity() and tests_before==evidence() and not changed else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-start,selected_tests=names,
        source_sha256=arguments.source_identity(),source_unchanged=before==arguments.source_identity(),test_sources_unchanged=tests_before==evidence(),
        protected_files=len(protected['files']),protected_changed=changed,failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_mmar_silence_restore_validation.json';history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(runs=[])
    history['runs'].append(run);history.update(latest=run,versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__),
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',vc='NOT_RUN'),
        limitations='Real tiny Loop56 normal/matched-silence and all4 Audio50 restoration arms, independent original training/codas, full BPE34111 head and WAV; complete995 variable-exit questions, released initialization and CUDA/vc explicitly fixtures. Offline existing dependencies, test-only torchaudio ABI adapter.')
    path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps(run),flush=True)
    return int(run['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
