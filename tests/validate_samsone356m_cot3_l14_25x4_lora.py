"""Offline CPU acceptance, no installs/remote weights/CUDA/job submissions."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
NEW='samsone356m_cot3_l14_25x4_lora'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test',action='append',default=[])
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    args=parser.parse_args()
    git_env=dict(os.environ)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(p.resolve()) for p in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*a,**kw:None if name=='torchaudio.lib._torchaudio' else original(name,*a,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    names=args.test or [f'test_{NEW}','test_samsone356m_cot3_adaptation','test_samsone_cot3_l11_25x4_lora']
    started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromName(name) for name in names))
    from samsone356m_cot3_l14_25x4_lora import contract
    package=contract.PACKAGE
    report={'latest':{'status':'PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
        'tests':result.testsRun,'skipped':len(result.skipped),'selection':names,'seconds':time.monotonic()-started,
        'failures':[{'test':str(t),'traceback':value} for t,value in result.errors+result.failures]},
        'versions':{'python':sys.version,'torch':str(torch.__version__),'transformers':transformers.__version__,
            'torchaudio':torchaudio.__version__,'soundfile':soundfile.__version__},
        'tested_code_identity':contract.code_identity(),'recipe':contract.RECIPE,
        'scope':'New native32 FP32 four-exit356 adaptation plus original18 CoT134 regression; official360 tokenizer/BPE; '
            'production960/15:5 LoRA forward/backward and32x960 meta325233920 trainable inventory; independent '
            'four-copy unroll vs shared core/gate/tail/norm/LoRA gradients,68-call answer and89 joint block calls; '
            'lambda0.01 native four-target CE/causality/gradient routing; mapping/filtering/stat-only data; '
            'two real Gloo processes run production joint trainer with explicit tiny geometry, empty-rank tail, '
            'mid-epoch and boundary full model/AdamW/RNG recovery; Bash single-submit/failure/cleanup. '
            'Tiny encoder/features, synthetic source and CLI interfaces explicit fixtures.',
        'production_checkpoint':'REMOTE_ONLY_NOT_RUN','cuda_nccl_3090':'NOT_RUN','remote_submission':'NOT_RUN',
        'test_only_audio_extension_adapter':True}
    parent=json.loads((package/'parent_sources.json').read_text(encoding='utf-8'))
    changed=[name for name,sha in parent['files'].items() if
        hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=sha]
    report['preservation']={'status':'PASS' if not changed else 'FAILED','protected_files':len(parent['files']),'changed':changed}
    files=[*package.glob('*.py'),ROOT/'tests'/f'test_{NEW}.py',ROOT/'tests'/f'{NEW}_cpu_worker.py',
        ROOT/'tests/samsone356m_cot3_training_fixture.py',ROOT/'tests/test_samsone356m_cot3_adaptation.py',Path(__file__)]
    for path in files:ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (package/'run.sh',ROOT/'code/RSmol'/f'run_{NEW}_3090.sh'):
        subprocess.run([bash,'-n',str(path)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    sync=(package/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(sync)==len(set(sync)) and all((ROOT/name).is_file() for name in sync)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',text=True,
        capture_output=True,cwd=ROOT,env=git_env)
    assert ignored.returncode in (0,1) and not ignored.stdout.strip(),ignored
    subprocess.run(['git','diff','--check'],check=True,cwd=ROOT,env=git_env)
    report['delivery_checks']={'python310_files':len(files),'bash_scripts':2,'readme_bash_blocks':len(blocks),
        'sync_files':len(sync),'sync_missing':[],'sync_ignored':[],'git_diff_check':'PASS'}
    if changed:report['latest']['status']='FAILED_PRESERVATION'
    path=ROOT/'audit_reports'/f'{NEW}_validation.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if old.get('latest'):
            report['previous_runs']=old.get('previous_runs',[])+[{k:v for k,v in old.items() if k!='previous_runs'}]
    path.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(report['latest']))
    return int(report['latest']['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
