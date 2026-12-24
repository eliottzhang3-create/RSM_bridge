"""Offline local validation; production checkpoints/data/GPU are not substituted."""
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
from build_samsone356m_repool_joint4_v2a import ROOT,PACKAGE,DELIVERY,WRAPPER
from validate_samsone356m_mesh_core_range import bootstrap


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir',action='append',type=Path,default=[])
    parser.add_argument('--test',action='append',default=[])
    args=parser.parse_args();bootstrap(args.dependency_dir)
    import test_samsone356m_repool_joint4_v2a as tests
    paths=[*PACKAGE.rglob('*.py'),*PACKAGE.rglob('*.json'),PACKAGE/'run.sh',PACKAGE/'README.md',WRAPPER,
        *ROOT.glob('tests/*samsone356m_repool_joint4_v2a*.py')]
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
    protected=json.loads((DELIVERY/'init214_parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    stable=before==hashes() and code==tests.contract.code_identity()
    ok=result.wasSuccessful() and not result.skipped and not changed and stable
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',tests=result.testsRun,
        skipped=len(result.skipped),selected_tests=args.test,seconds=round(time.monotonic()-start,3),
        failures=[dict(test=str(t),traceback=e) for t,e in result.failures+result.errors],source_stable_during_tests=stable,
        source_raw_sha256=hashes(),code_identity=tests.contract.code_identity(),protected_files=len(protected),protected_changed=changed,
        versions=dict(python=sys.version,torch=str(tests.torch.__version__),transformers=tests.importlib.import_module('transformers').__version__),
        recipe=tests.contract.RECIPE,python310_ast='PASS',bash_syntax='PASS',local_cuda_available=tests.torch.cuda.is_available(),
        scope='Real tiny32/complete native tokenizer/WAV/sealed S2; explicit fabricated original505 step214 header and learned full FP32 tensors/moments fixture, mock raw1500 features. Strict full model-only inheritance including unequal P1/P2, learned routers/QK/Norm/gamma/dynamic gates; BF16/no_init skeleton restore; source lineage and invalid inventory rejection; new Adam1/RNG/data E1/cursor0 and8528 steps, source read-only and older-init selection; independent dense retrieval and full MeSH equations/all gradients; exact495 E1/E2 and502 E3/E4, both4264 LR cycles; four-epoch Gloo staging training and phase-boundary resumes. Actual random WhisperTiny structure where stated. Historical published_fixture/build_fixture_bundle are test-only compatibility references for B/C, never production initialization. Not production step214 weights/data/GPU.',
        production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    path=ROOT/'audit_reports/samsone356m_repool_joint4_v2a_validation.json'
    history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    history['validation_runs'].append(report);history['latest']=report
    path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
