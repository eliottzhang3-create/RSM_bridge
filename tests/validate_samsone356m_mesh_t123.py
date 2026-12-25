"""Offline CPU/Gloo validation of exactly one isolated T1/T2/T3 route."""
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
from build_samsone356m_mesh_t123 import ROOT,CODE,NAMES,DELIVERY
from validate_samsone356m_mesh_core_range import bootstrap


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=int,choices=(1,2,3),required=True)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[]);p.add_argument('--test',action='append',default=[])
    args=p.parse_args();bootstrap(args.dependency_dir)
    import test_samsone356m_mesh_t123 as tests
    tests.configure(args.experiment);package=tests.PACKAGE;wrapper=tests.WRAPPER
    files=[*package.rglob('*.py'),*package.rglob('*.json'),package/'run.sh',package/'README.md',wrapper,*ROOT.glob('tests/*samsone356m_mesh_t123*.py')]
    def hashes():return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    before=hashes();code=tests.contract.code_identity();start=time.monotonic()
    suite=unittest.TestSuite(tests.Tests(n) for n in args.test) if args.test else unittest.defaultTestLoader.loadTestsFromTestCase(tests.Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for f in files:
        if f.suffix=='.py':ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for f in (package/'run.sh',wrapper):subprocess.run([bash,'-n',str(f)],check=True)
    for s in re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=s,text=True,check=True)
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    stable=before==hashes() and code==tests.contract.code_identity();ok=result.wasSuccessful() and not result.skipped and stable and not changed
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',experiment=args.experiment,tests=result.testsRun,
        skipped=len(result.skipped),seconds=round(time.monotonic()-start,3),selected_tests=args.test,source_stable_during_tests=stable,
        code_identity=tests.contract.code_identity(),source_raw_sha256=hashes(),protected_files=len(protected),protected_changed=changed,
        recipe=tests.contract.RECIPE,geometry=tests.contract.geometry(272824),python310_ast='PASS',bash_syntax='PASS',local_cuda_available=tests.torch.cuda.is_available(),
        versions=dict(python=sys.version,torch=str(tests.torch.__version__),transformers=tests.importlib.import_module('transformers').__version__),
        failures=[dict(test=str(t),traceback=e) for t,e in result.failures+result.errors],
        scope='Real tiny native32/full tokenizer/WAV/sealed S2, explicit ToyWhisper/raw1500 and published-BF16 fixtures. Dedicated full constructor uses actual random WhisperTiny and BF16/no_init LM16. Independent47-layer MeSH equations, effective-W LoRA and full gradients, T1 last-block scope/gradient, T3 dense V2B math, full Adam/save/reload probe, two-process Gloo staging/two epochs and3 resumes. Not production weights/audio/GPU.',
        production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    path=ROOT/f'audit_reports/samsone356m_mesh_t{args.experiment}_validation.json';history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    history['validation_runs'].append(report);history['latest']=report;path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({n:report[n] for n in ('status','experiment','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
