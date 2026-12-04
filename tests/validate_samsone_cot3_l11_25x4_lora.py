"""Offline CPU validation; no installs, remote assets or GPU submissions."""
import argparse
import ast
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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',action='append',default=[])
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(x.resolve()) for x in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    original=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*a,**kw:None if name=='torchaudio.lib._torchaudio' else original(name,*a,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    started=time.monotonic()
    names=args.test or ['test_samsone_cot3_l11_25x4_lora']
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in names)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    from samsone_cot3_l11_25x4_lora import contract
    package=contract.PACKAGE
    files=[*package.glob('*.py'),*ROOT.glob('tests/*cot3*lora*.py'),ROOT/'tests/samsone_cot3_training_fixture.py']
    for file in files: ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in (ROOT/'code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh',package/'run.sh'):
        subprocess.run([bash,'-n',str(file)],check=True)
    report={'latest':{'status':'PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
        'tests':result.testsRun,'skipped':len(result.skipped),'selection':names,'seconds':time.monotonic()-started,
        'failures':[{'test':str(t),'traceback':value} for t,value in result.errors+result.failures]},
        'versions':{'python':sys.version,'torch':str(torch.__version__),'transformers':transformers.__version__,
            'torchaudio':torchaudio.__version__,'soundfile':soundfile.__version__},
        'tested_code_identity':contract.code_identity(),'recipe':contract.RECIPE,
        'scope':'Native tiny 30-layer FP32 Llama, full official Samsone tokenizer, real SoundFile WAV frontend and native projector; joint four-target CE and independent causal/gradient oracle; real two-rank CPU Gloo trainer with complete AdamW/RNG resume. Small audio features/encoder and CLI interfaces are explicit fixtures.',
        'test_only_torchaudio_extension_adapter':True,'python310_syntax_files':len(files),'bash_scripts':2,
        'production_checkpoint':'REMOTE_ONLY_NOT_RUN','CUDA_NCCL_3090_MEMORY':'NOT_RUN','remote_submission':'NOT_RUN'}
    readme=package/'README.md'
    if readme.exists():
        blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf-8'),re.S)
        for block in blocks: subprocess.run([bash,'-n'],input=block,text=True,check=True)
        report['readme_bash_blocks']=len(blocks)
    sync=package/'sync_files.txt'
    if sync.exists():
        paths=sync.read_text(encoding='utf-8').splitlines()
        missing=[name for name in paths if not (ROOT/name).is_file()]
        ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(paths)+'\n',text=True,capture_output=True,cwd=ROOT)
        if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
            raise ValueError(f'sync missing/ignored: {missing} {ignored.stdout} {ignored.stderr}')
        report['sync_files']=len(paths)
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    path=ROOT/'audit_reports/samsone_cot3_l11_25x4_lora_validation.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        report['previous_runs']=old.get('previous_runs',[])+[{k:v for k,v in old.items() if k!='previous_runs'}]
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(report['latest']))
    return int(not result.wasSuccessful() or bool(result.skipped))

if __name__=='__main__':raise SystemExit(main())
