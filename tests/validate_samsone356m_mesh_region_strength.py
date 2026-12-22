"""Offline CPU validation using already installed project dependencies; no installation."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[1]
WORK=REPO/'audit_reports'

def main():
    p=argparse.ArgumentParser();p.add_argument('--deployed',action='store_true',default=True);p.add_argument('--test',action='append');a=p.parse_args()
    stage=REPO if a.deployed else WORK/'_region_strength_impl'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    sys.path[:0]=[str(stage/'code/RSmol'),str(REPO/'code/RSmol'),str(stage/'tests'),str(REPO/'tests')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    sys.path.insert(0,str(REPO/'.hrm_test_runtime/audio_packages'))
    import torch
    find,glob=importlib.util.find_spec,Path.glob
    def audio_glob(path,pattern,*args,**kw):
        if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):return iter(())
        return glob(path,pattern,*args,**kw)
    with patch('importlib.util.find_spec',lambda name,*args,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*args,**kw)),patch.object(Path,'glob',audio_glob):import torchaudio
    import transformers
    torch.set_num_threads(1)
    from samsone356m_mesh_region_strength import config
    config.parents()
    before=config.source_identity();started=time.monotonic()
    selected=a.test or ['test_samsone356m_mesh_region_strength',
        'test_samsone356m_stage2_six_variants_eval.L14L24Restore',
        'test_samsone356m_mesh_stage2_from_released_eval.Restore']
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in selected)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*config.PACKAGE.glob('*.py'),stage/'tests/test_samsone356m_mesh_region_strength.py']
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    shells=[]
    for path in (config.PACKAGE/'run.sh',config.PACKAGE.parent/'run_samsone356m_mesh_region_strength_3090.sh'):
        r=subprocess.run(['C:/Program Files/Git/bin/bash.exe','-n',str(path)],capture_output=True,text=True)
        shells.append(dict(file=str(path),returncode=r.returncode,stderr=r.stderr))
    config.parents()
    report=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and before==config.source_identity() and all(s['returncode']==0 for s in shells) else 'FAILED',
        tests=result.testsRun,skips=len(result.skipped),seconds=time.monotonic()-started,protected_files=len(config.parents()),
        source_stable=before==config.source_identity(),source_sha256=config.source_identity(),
        versions=dict(torch=str(torch.__version__),transformers=transformers.__version__,torchaudio=torchaudio.__version__),
        failures=[dict(test=str(t),traceback=trace) for t,trace in result.failures+result.errors],bash=shells,deployed=a.deployed,
        scope='Real tiny 32-layer/43-or47-call models, actual BPE/WAV, fixture inputs and mock vc. Production checkpoints/audio corpus/CUDA/vc NOT_RUN.',
        test_only_torchaudio_native_extension_adaptation=True)
    WORK.mkdir(exist_ok=True)
    path=WORK/'samsone356m_mesh_region_strength_validation.json'
    history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(runs=[])
    history['runs'].append(report);history['latest']=report
    path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return int(report['status']!='PASS_LOCAL_CPU')

if __name__=='__main__':raise SystemExit(main())
