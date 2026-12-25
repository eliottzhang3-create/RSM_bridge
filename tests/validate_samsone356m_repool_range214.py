"""Offline verification of one isolated214-reset range experiment at a time."""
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
from build_samsone356m_repool_range214 import ROOT,CODE,NAMES,DELIVERY
from validate_samsone356m_mesh_core_range import bootstrap

def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,choices=(10,5),required=True)
    p.add_argument('--dependency-dir',action='append',type=Path,default=[]);p.add_argument('--test',action='append',default=[])
    args=p.parse_args();bootstrap(args.dependency_dir)
    import test_samsone356m_repool_range214 as tests
    tests.configure(args.start);package=tests.PACKAGE;wrapper=tests.WRAPPER
    paths=[*package.rglob('*.py'),*package.rglob('*.json'),package/'run.sh',wrapper,*ROOT.glob('tests/*samsone356m_repool_range214*.py'),*ROOT.glob('tests/repool_range214_templates/*.py')]
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    before=hashes();code=tests.contract.code_identity();start=time.monotonic()
    suite=unittest.TestSuite(tests.Tests(n) for n in args.test) if args.test else unittest.defaultTestLoader.loadTestsFromTestCase(tests.Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (package/'run.sh',wrapper):subprocess.run([bash,'-n',str(path)],check=True)
    if (package/'README.md').exists():
        for block in re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    external=json.loads((DELIVERY/'concurrent_updates.json').read_text(encoding='utf-8'))['files'] if (DELIVERY/'concurrent_updates.json').exists() else {}
    for n,v in external.items():
        assert protected[n]==v['original_sha256']
        protected[n]=v['current_sha256']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    stable=before==hashes() and code==tests.contract.code_identity();ok=result.wasSuccessful() and not result.skipped and not changed and stable
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',core_start=args.start,tests=result.testsRun,skipped=len(result.skipped),selected_tests=args.test,
        seconds=round(time.monotonic()-start,3),failures=[dict(test=str(t),traceback=e) for t,e in result.failures+result.errors],
        source_stable_during_tests=stable,source_raw_sha256=hashes(),code_identity=tests.contract.code_identity(),protected_files=len(protected),protected_changed=changed,documented_concurrent_updates=external,
        recipe=tests.contract.RECIPE,local_cuda_available=tests.torch.cuda.is_available(),python310_ast='PASS',bash_syntax='PASS',
        scope='Explicit tiny32 BF16 published-state fixture; real native tokenizer/WAV/sealed S2 and raw1500 fixture; dynamic V2A dense equations and complete range-aware MeSH gradients; original214 LR prefix and4264 schedule; actual reduced preparation2 plus formal4-update two-rank Gloo with prefix-data and model-only reset/full-state resume checks. Real random Whisper structure where stated. Production214 updates/weights/audio/GPU are not simulated as real results.',
        production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    out=ROOT/f'audit_reports/samsone356m_repool_l{args.start}_28_prep214_validation.json'
    history=json.loads(out.read_text(encoding='utf-8')) if out.exists() else dict(validation_runs=[])
    history['validation_runs'].append(report);history['latest']=report;out.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','core_start','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)

if __name__=='__main__':raise SystemExit(main())
