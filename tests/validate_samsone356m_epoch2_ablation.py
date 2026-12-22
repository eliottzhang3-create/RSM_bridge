"""Offline CPU/Gloo validation of one sequential T1/T2/T3/T4 implementation."""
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
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
from validate_samsone356m_mesh_core_range import bootstrap
from build_samsone356m_epoch2_ablation import VARIANTS,DELIVERY


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    parser.add_argument('--test',action='append',default=[])
    args=parser.parse_args();bootstrap(args.dependency_dir)
    import torch,transformers,soundfile
    import test_samsone356m_epoch2_ablation as tests
    cls=tests.case(args.variant);c=tests.contract;package=c.PACKAGE
    names=('test_samsone356m_epoch2_ablation.py','samsone356m_epoch2_cpu_worker.py',
        'validate_samsone356m_epoch2_ablation.py','build_samsone356m_epoch2_ablation.py','samsone356m_epoch2_view_template.py',
        'test_samsone356m_direct_s2_ablation.py','test_samsone356m_mesh_core_range.py','validate_samsone356m_mesh_core_range.py')
    sources=[*package.rglob('*.py'),*package.rglob('*.json'),package/'README.md',package/'run.sh',
        package.parent/('run_'+package.name+'_3090.sh'),*(ROOT/'tests'/n for n in names)]
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before=hashes();identity=c.code_identity();started=time.monotonic()
    suite=unittest.TestSuite(cls(name) for name in args.test) if args.test else unittest.defaultTestLoader.loadTestsFromTestCase(cls)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for p in sources:
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for p in (package/'run.sh',package.parent/('run_'+package.name+'_3090.sh')):subprocess.run([bash,'-n',str(p)],check=True)
    for block in re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    stable=before==hashes() and identity==c.code_identity()
    ok=result.wasSuccessful() and not result.skipped and not changed and stable
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',
        variant=args.variant,package=package.name,schema=c.SCHEMA,stage=c.STAGE,recipe=c.RECIPE,
        tests=result.testsRun,skipped=len(result.skipped),selected_tests=args.test,seconds=round(time.monotonic()-started,3),
        failures=[dict(test=str(t),traceback=error) for t,error in result.failures+result.errors],
        source_stable_during_tests=stable,source_raw_sha256=hashes(),code_identity=c.code_identity(),
        protected_files=len(protected),protected_changed=changed,python310_ast='PASS',bash_syntax='PASS',
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__),
        scope='Real tiny-width native32 or L14-24 five-slot MeSH43, full tokenizer/real WAV/sealed S2; complete published-state loading with explicit tiny constructor/encoder fixtures; original tokens, epoch2 exact gold-slot mapping and deterministic24 permutations for T1/T2; seed2026 original views for T3/T4; all4264 LRs/sampling/gradients/frozen roles, independent micro-mean objective and two-process Gloo, full33-row two-epoch trainer with actual text-view assertions and full model/Adam/RNG mid-epoch/boundary resume; longest-view smoke and real Bash with explicit conda/vc fixtures. Selected runs cover only named tests.',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    path=ROOT/f'audit_reports/samsone356m_epoch2_{args.variant}_validation.json'
    history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    history['validation_runs'].append(report);history['latest']=report
    path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','variant','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
