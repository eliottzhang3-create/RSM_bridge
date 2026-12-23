"""Offline source495/MeSH E3/E4 baseline checks, without an acoustic branch."""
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
from build_samsone356m_mesh_e3e4_baseline import PACKAGE,DELIVERY,WRAPPER

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dependency-dir',action='append',type=Path,default=[]);parser.add_argument('--test',action='append',default=[])
    args=parser.parse_args();bootstrap(args.dependency_dir)
    import test_samsone356m_mesh_e3e4_baseline as tests
    paths=[*PACKAGE.rglob('*.py'),*PACKAGE.rglob('*.json'),PACKAGE/'run.sh',PACKAGE/'README.md',WRAPPER,
        *(ROOT/'tests'/n for n in ('build_samsone356m_mesh_e3e4_baseline.py','test_samsone356m_mesh_e3e4_baseline.py','samsone356m_mesh_e3e4_baseline_cpu_worker.py','validate_samsone356m_mesh_e3e4_baseline.py','check_samsone356m_mesh_e3e4_baseline_delivery.py','test_samsone356m_acoustic_qnorm.py'))]
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    before=hashes();code=tests.contract.code_identity();start=time.monotonic()
    suite=unittest.TestSuite(tests.Tests(n) for n in args.test) if args.test else unittest.defaultTestLoader.loadTestsFromTestCase(tests.Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for p in paths:
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for p in (PACKAGE/'run.sh',WRAPPER):subprocess.run([bash,'-n',str(p)],check=True)
    if (PACKAGE/'README.md').exists():
        for block in re.findall(r'```bash\n(.*?)```',(PACKAGE/'README.md').read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    stable=before==hashes() and code==tests.contract.code_identity()
    ok=result.wasSuccessful() and not result.skipped and stable and not changed
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),selected_tests=args.test,
        seconds=round(time.monotonic()-start,3),source_stable_during_tests=stable,code_identity=tests.contract.code_identity(),source_raw_sha256=hashes(),
        protected_files=len(protected),protected_changed=changed,recipe=tests.contract.RECIPE,
        versions=dict(python=sys.version,torch=str(tests.torch.__version__),transformers=tests.importlib.import_module('transformers').__version__),
        failures=[dict(test=str(t),traceback=e) for t,e in result.failures+result.errors],python310_ast='PASS',bash_syntax='PASS',
        scope='Tiny32 native Transformer, real tokenizer/WAV/sealed S2; explicit learned495 complete-state header fixtures and raw1500 encoder/features, not production weights. No LoRA; exact old E3/E4 permutations/tokens/labels/sample shuffle; all base roles trainable from first update; all4264 LR positions; independent complete MeSH output and gradient equations; source495 and acoustic501 zero-exit shared tensor/logit/gradient equivalence; owning CPU snapshot validation/save/reload and real probe publication/restoration; real two-process Gloo two-epoch local-staging training with three full-state resume points. Selected runs cover only named tests.',
        local_cuda_available=tests.torch.cuda.is_available(),production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    out=ROOT/'audit_reports/samsone356m_mesh_e3e4_baseline_validation.json';history=json.loads(out.read_text(encoding='utf-8')) if out.exists() else {'validation_runs':[]}
    history['validation_runs'].append(report);history['latest']=report;out.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({n:report[n] for n in ('status','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)

if __name__=='__main__':raise SystemExit(main())
