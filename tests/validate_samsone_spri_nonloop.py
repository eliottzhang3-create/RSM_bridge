"""Offline CPU/Gloo delivery validation using only existing dependencies."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    args=parser.parse_args()
    sys.path[:0]=[str(p.resolve()) for p in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    from samsone_spri_nonloop_baseline.contract import code_identity,RECIPE,geometry
    package=ROOT/'code/RSmol/samsone_spri_nonloop_baseline'
    tests=[ROOT/'tests'/n for n in ('test_samsone_spri_nonloop.py','samsone_spri_nonloop_cpu_worker.py','samsone_spri_nonloop_gradient_reference.py','validate_samsone_spri_nonloop.py')]
    files=[*package.glob('*.py'),*tests,package/'run.sh',ROOT/'code/RSmol/run_samsone_spri_nonloop_baseline_3090.sh']
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    before=hashes();identity=code_identity();start=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_samsone_spri_nonloop'))
    for p in files:
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for p in (package/'run.sh',ROOT/'code/RSmol/run_samsone_spri_nonloop_baseline_3090.sh'):
        subprocess.run([bash,'-n',str(p)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    parent=json.loads((package/'parent_sources.json').read_text())['protected_sha256']
    changed=[p for p,h in parent.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    entries=(package/'sync_files.txt').read_text().splitlines()
    missing=[p for p in entries if not (ROOT/p).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True)
    stable=identity==code_identity() and before==hashes()
    status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and not changed and not missing and ignored.returncode==1 and not ignored.stdout and stable else 'FAILED'
    report=dict(status=status,tests=result.testsRun,skipped=len(result.skipped),seconds=round(time.monotonic()-start,3),
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures],source_stable_during_tests=stable,
        code_identity=code_identity(),source_raw_sha256=hashes(),protected_files=len(parent),protected_changed=changed,
        delivery_checks=dict(python310='PASS',bash='PASS',readme_bash_blocks=len(blocks),sync_paths=len(entries),missing=missing,ignored=ignored.stdout),
        geometry=geometry(1477384),recipe=RECIPE,
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__,torchaudio=torchaudio.__version__),
        scope='Native30/34111 tiny LM and full tokenizer/WAV; actual schema42 source restorer with published-construction fixture, exact full state/source-logit identity and no SVD/old optimizer; independent mean20/branch/global gradient references; production576/1536/9:3 meta inventory; matching loop data order, geometry and original LR; real two Gloo ranks forced sparse GA/empty-rank tail, two epochs and epoch-boundary model/Adam/RNG resume; smoke exact restoration; raw staging; actual Bash with conda-vc fixtures.',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN')
    output=ROOT/'audit_reports/samsone_spri_nonloop_validation.json'
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','source_stable_during_tests','protected_files','protected_changed')}),flush=True)
    return int(status!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
