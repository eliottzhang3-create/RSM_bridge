"""Fixed-source regression for the in-place L10 constant-preparation-LR revision."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import unittest
from build_samsone356m_repool_range214 import ROOT,CODE,DELIVERY,NAMES
from validate_samsone356m_mesh_core_range import bootstrap

def main():
    p=argparse.ArgumentParser();p.add_argument('--dependency-dir',action='append',type=Path,default=[]);p.add_argument('--test',action='append',default=[])
    args=p.parse_args();bootstrap(args.dependency_dir)
    import test_samsone356m_l10_constprep as tests
    tests.configure(10);package=tests.PACKAGE
    sources=[*package.rglob('*.py'),*package.rglob('*.json'),package/'run.sh',package/'README.md',tests.WRAPPER,
        *ROOT.glob('tests/*samsone356m_l10_constprep*.py'),ROOT/'tests/test_samsone356m_repool_range214.py',
        ROOT/'tests/samsone356m_repool_range214_cpu_worker.py']
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before=hashes();code=tests.contract.code_identity();start=time.monotonic()
    suite=unittest.TestSuite(tests.Tests(n) for n in args.test) if args.test else unittest.defaultTestLoader.loadTestsFromTestCase(tests.Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for path in sources:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (package/'run.sh',tests.WRAPPER):subprocess.run([bash,'-n',str(path)],check=True)
    for block in re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    snapshot=json.loads((DELIVERY/'l10_constprep_before.json').read_text(encoding='utf-8'))
    allowed={f'code/RSmol/{NAMES[10]}/'+n for n in ('contract.py','optimization.py','checkpoint.py','train.py','smoke.py','README.md')}
    allowed.add('code/RSmol/run_'+NAMES[10]+'_3090.sh')
    protected={**snapshot['protected_files'],**{n:h for n,h in snapshot['before_files'].items() if n not in allowed}}
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    stable=before==hashes() and code==tests.contract.code_identity()
    ok=result.wasSuccessful() and not result.skipped and not changed and stable
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),selected_tests=args.test,
        seconds=round(time.monotonic()-start,3),failures=[dict(test=str(t),traceback=e) for t,e in result.failures+result.errors],
        source_stable_during_tests=stable,source_raw_sha256=hashes(),code_identity=tests.contract.code_identity(),protected_files=len(protected),protected_changed=changed,
        recipe=tests.contract.RECIPE,python310_ast='PASS',bash_syntax='PASS',local_cuda_available=tests.torch.cuda.is_available(),
        scope='Explicit tiny32 BF16 published-state fixture, native tokenizer/WAV/sealed S2, raw1500 fixture. All214 preparation LR values constant1e-6 and all4264 formal LR positions unchanged; actual reduced prepare2 plus two formal epochs4 updates and six two-rank Gloo resume points; actual LR-used/next metrics checked in every split. Both-stage probe save/reload/state restoration and real random Whisper/vendor BF16 construct; L5 and shared tests unchanged.',
        production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    out=ROOT/'audit_reports/samsone356m_l10_constprep_validation.json';history=json.loads(out.read_text(encoding='utf-8')) if out.exists() else dict(validation_runs=[])
    history['validation_runs'].append(report);history['latest']=report;out.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)

if __name__=='__main__':raise SystemExit(main())
