"""Offline CPU/Gloo validation; production weights/audio/CUDA remain remote."""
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
from build_samsone356m_acoustic_bodylast_qnorm import PACKAGE,DELIVERY,WRAPPER


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dependency-dir',type=Path,action='append',default=[]);p.add_argument('--test',action='append',default=[])
    args=p.parse_args();bootstrap(args.dependency_dir)
    import torch,transformers,soundfile
    import test_samsone356m_acoustic_bodylast_qnorm as tests
    sources=[*PACKAGE.rglob('*.py'),*PACKAGE.rglob('*.json'),PACKAGE/'run.sh',WRAPPER,
        *(ROOT/'tests'/n for n in ('build_samsone356m_acoustic_bodylast_qnorm.py','test_samsone356m_acoustic_bodylast_qnorm.py',
            'samsone356m_acoustic_bodylast_qnorm_cpu_worker.py','validate_samsone356m_acoustic_bodylast_qnorm.py',
            'test_samsone356m_acoustic_qnorm.py'))]
    def hashes():return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    before=hashes();identity=tests.contract.code_identity();started=time.monotonic()
    suite=unittest.TestSuite(tests.Tests(n) for n in args.test) if args.test else unittest.defaultTestLoader.loadTestsFromTestCase(tests.Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for path in sources:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (PACKAGE/'run.sh',WRAPPER):subprocess.run([bash,'-n',str(path)],check=True)
    if (PACKAGE/'README.md').exists():
        for block in re.findall(r'```bash\n(.*?)```',(PACKAGE/'README.md').read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    prior=json.loads((ROOT/'audit_reports/samsone356m_acoustic_bodylast_reinit214_before.json').read_text(encoding='utf-8'))
    allowed={f'code/RSmol/{PACKAGE.name}/{n}' for n in ('contract.py','initialization.py','model.py','preflight.py','README.md')}
    allowed.add(WRAPPER.relative_to(ROOT).as_posix())
    unexpected=[n for n,h in prior['files'].items() if n not in allowed and hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    fix=json.loads((ROOT/'audit_reports/samsone356m_acoustic_bodylast_reinit214_noinit_before.json').read_text(encoding='utf-8'))
    fix_allowed={f'code/RSmol/{PACKAGE.name}/{n}' for n in ('initialization.py','README.md')}
    unexpected_fix=[n for n,h in fix['files'].items() if n not in fix_allowed and hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    dtype_before=json.loads((ROOT/'audit_reports/samsone356m_acoustic_bodylast_reinit214_dtype_before.json').read_text(encoding='utf-8'))
    unexpected_dtype=[n for n,h in dtype_before['files'].items() if n not in fix_allowed and hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    stable=before==hashes() and identity==tests.contract.code_identity()
    ok=result.wasSuccessful() and not result.skipped and stable and not changed and not unexpected and not unexpected_fix and not unexpected_dtype
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),selected_tests=args.test,
        seconds=round(time.monotonic()-started,3),source_stable_during_tests=stable,source_raw_sha256=hashes(),code_identity=tests.contract.code_identity(),
        schema=tests.contract.SCHEMA,stage=tests.contract.STAGE,recipe=tests.contract.RECIPE,protected_files=len(protected),protected_changed=changed,
        unexpected_reinit_changes=unexpected,
        unexpected_noinit_fix_changes=unexpected_fix,
        unexpected_dtype_fix_changes=unexpected_dtype,
        failures=[dict(test=str(t),traceback=error) for t,error in result.failures+result.errors],python310_ast='PASS',bash_syntax='PASS',
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__),
        scope='Real tiny32 MeSH47/native tokenizer/real WAV/sealed S2. Real prepare->build->construct->vendor config-only BF16 LM/full real WhisperTiny->FP32 source load->native extractor->forward chain; LM width/projector output shrink to16, source step214 headers/random learned tensors are fixtures. Source FP32 exact values preserved before unchanged MeSH install, full tensor/Parameter/tie/RNG preservation, deterministic NaN placeholders and distinct shape/dtype/nonfinite diagnostics; source optimizer/RNG ignored/new empty Adam/initial LR. Real two-process Gloo33-row two-epoch fresh training and mid-epoch/boundary resume. Independent architecture/gradient/causality/BODY-last/50-150/LR checks remain. Main trainer raw1500 encoder/features and vc are fixtures; real WhisperTiny tests use random checkpoint values. Production weights/CUDA unavailable. Selected runs cover only named tests.',
        production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    path=ROOT/'audit_reports/samsone356m_acoustic_bodylast_qnorm_validation.json'
    history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    history['validation_runs'].append(report);history['latest']=report;path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({n:report[n] for n in ('status','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
