"""Offline acceptance of fixed Eureka checkpoints and six native eval jobs."""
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


def main():
    sys.path.insert(0,str(ROOT/'tests'))
    from validate_eureka_analysis import setup
    setup();os.environ['CUDA_VISIBLE_DEVICES']=''
    from eureka_s2_checkpoint_eval import arguments,registry
    before=arguments.source_identity();started=time.monotonic()
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in (sys.argv[1:] or ['test_eureka_s2_checkpoint_eval']))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=[*registry.PACKAGE.glob('*.py'),ROOT/'tests/test_eureka_s2_checkpoint_eval.py',Path(__file__)]
    for f in files:
        raw=f.read_bytes();ast.parse(raw.decode('utf-8'),feature_version=(3,10))
        assert b'\r\n' not in raw and all(x.rstrip()==x for x in raw.decode('utf-8').splitlines()),str(f)
    parents=json.loads((registry.PACKAGE/'parent_sources.json').read_text())
    changed=[p for p,sha in parents.items() if hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=sha]
    if changed:raise ValueError('protected sources changed: '+str(changed))
    rm=json.loads((registry.PACKAGE/'rm_before.json').read_text())
    assert hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm['bytes']:]).hexdigest()==rm['sha256']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for f in (registry.PACKAGE/'run.sh',registry.ROOT/'run_eureka_s2_checkpoint_eval_3090.sh'):
        subprocess.run([bash,'-n',str(f)],check=True)
    readme=registry.PACKAGE/'README.md'
    if readme.exists():
        for block in re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf-8'),re.S):
            subprocess.run([bash,'-n'],input=block,text=True,check=True)
    sync=(registry.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert all((ROOT/name).is_file() for name in sync),'missing sync files'
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',
        text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode in (0,1) and not ignored.stdout.strip(),dict(
        returncode=ignored.returncode,stdout=ignored.stdout,stderr=ignored.stderr)
    assert before==arguments.source_identity(),'source changed during tests'
    import torch,transformers
    report=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-started,
        errors=[dict(test=str(t),traceback=tb) for t,tb in result.errors+result.failures],
        versions=dict(torch=str(torch.__version__),transformers=transformers.__version__),
        tested_source_identity=before,protected_sources=len(parents),protected_sources_unchanged=True,
        python310_sources=len(files),sync_paths=len(sync),original_RM_tail_preserved=True,protocol=arguments.protocol(),
        production_checkpoint='NOT_LOADED',CUDA_NCCL='NOT_RUN',vc='EXPLICIT_FIXTURE_ONLY',
        fixtures='Real small Qwen3-28/Whisper2/MoE, full native tokenizer/head and WAV; synthetic full1000/full3000 cohorts and declared checkpoint/admission boundaries. No production GPU score.')
    out=ROOT/'audit_reports/eureka_s2_checkpoint_eval_validation.json'
    history=json.loads(out.read_text()).get('runs',[]) if out.exists() else []
    report['runs']=history+[{k:report[k] for k in ('status','tests','skipped','seconds','errors','tested_source_identity')}]
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','errors','tested_source_identity')}))
    return int(report['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
