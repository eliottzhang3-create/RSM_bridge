"""Offline CPU/Gloo validation of isolated L14-28x2 with epoch-two permutations."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
from validate_samsone356m_mesh_core_range import bootstrap
from build_samsone356m_mesh_l14_28_epoch2_permute import PACKAGE,DELIVERY,WRAPPER


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    parser.add_argument('--test',action='append',default=[])
    args=parser.parse_args();bootstrap(args.dependency_dir)
    import torch,transformers,soundfile
    import test_samsone356m_mesh_l14_28_epoch2_permute as tests
    cls=tests.case();c=tests.contract
    names=('build_samsone356m_mesh_l14_28_epoch2_permute.py','test_samsone356m_mesh_l14_28_epoch2_permute.py',
        'samsone356m_mesh_l14_28_epoch2_permute_cpu_worker.py','validate_samsone356m_mesh_l14_28_epoch2_permute.py',
        'test_samsone356m_epoch2_ablation.py','test_samsone356m_mesh_core_range.py',
        'test_samsone356m_direct_s2_ablation.py','validate_samsone356m_mesh_core_range.py')
    sources=[*PACKAGE.rglob('*.py'),*PACKAGE.rglob('*.json'),PACKAGE/'README.md',PACKAGE/'run.sh',WRAPPER,
        *(ROOT/'tests'/name for name in names)]
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before=hashes();identity=c.code_identity();started=time.monotonic()
    suite=unittest.TestSuite(cls(name) for name in args.test) if args.test else unittest.defaultTestLoader.loadTestsFromTestCase(cls)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for path in sources:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (PACKAGE/'run.sh',WRAPPER):subprocess.run([bash,'-n',str(path)],check=True)
    for block in re.findall(r'```bash\n(.*?)```',(PACKAGE/'README.md').read_text(encoding='utf-8'),re.S):
        subprocess.run([bash,'-n'],input=block,text=True,check=True)
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[name for name,value in protected.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    stable=before==hashes() and identity==c.code_identity()
    ok=result.wasSuccessful() and not result.skipped and not changed and stable
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',
        package=PACKAGE.name,schema=c.SCHEMA,stage=c.STAGE,recipe=c.RECIPE,
        tests=result.testsRun,skipped=len(result.skipped),selected_tests=args.test,seconds=round(time.monotonic()-started,3),
        failures=[dict(test=str(t),traceback=error) for t,error in result.failures+result.errors],
        source_stable_during_tests=stable,source_raw_sha256=hashes(),code_identity=c.code_identity(),
        protected_files=len(protected),protected_changed=changed,python310_ast='PASS',bash_syntax='PASS',
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__),
        historical_geometry=c.geometry(272824),
        scope='Real tiny-width native32 MeSH47 with actual L14-28 shared-layer/eager-SDPA trajectory and single exit; independent five-slot equations/full gradients; complete published BF16 state with explicit tiny constructor/encoder/features fixture; original47 initial states/loss/gradients/Adam update exact equality; T2 exact epoch1/2 tokens, permutation plan/gold-slot mapping/statistics, full tokenizer/real WAV/sealed S2/no500/context8192; all4264 LR/sampling; longest-view smoke state/RNG restore; real two-process Gloo micro-mean reference and empty-rank tail, full33-row two-epoch trainer with actual text assertions and mid-epoch/boundary full model/Adam/RNG resume; foreign range/policy/seed checkpoints and private tmpfs rejection; real Bash with conda/vc fixtures. Selected tests cover only named cases.',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    path=ROOT/'audit_reports/samsone356m_mesh_l14_28_epoch2_permute_validation.json'
    history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    history['validation_runs'].append(report);history['latest']=report
    path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({n:report[n] for n in ('status','tests','skipped','seconds','protected_files','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
