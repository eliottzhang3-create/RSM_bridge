"""Offline CPU numerical/native-input/DDP checks, with existing local packages."""
from __future__ import annotations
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
ROOT = Path(__file__).resolve().parents[1]


def setup():
    sys.path.insert(0,str(ROOT/'tests'))
    from validate_eureka_analysis import setup as existing_setup
    existing_setup()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(1)


def main():
    setup()
    started = time.monotonic()
    names = sys.argv[1:] or ['test_eureka_hybrid_options_answer']
    from eureka_s2_l9_15attn2_l18_26x2_options_answer.contract import code_identity
    starting_identity=code_identity()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    from eureka_s2_l9_15attn2_l18_26x2_options_answer import contract
    from eureka_s2_l9_15attn2_l18_26x2_options_answer.adapters import expected_parameters
    syntax = [*contract.PACKAGE.glob('*.py'),ROOT/'tests/test_eureka_hybrid_options_answer.py',
        ROOT/'tests/eureka_hybrid_options_answer_fixture.py',ROOT/'tests/eureka_hybrid_options_answer_cpu_worker.py',
        ROOT/'tests/eureka_hybrid_options_answer_oracle.py',Path(__file__)]
    for path in syntax:
        ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    for path in (contract.PACKAGE/'run.sh',contract.ROOT/'run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh'):
        subprocess.run([bash,'-n',str(path)],check=True)
    parents = json.loads((contract.PACKAGE/'parent_sources.json').read_text())
    changed = [p for p,sha in parents.items() if hashlib.sha256(
        (ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() != sha]
    if changed:
        raise ValueError(f'original source files changed: {changed}')
    before = json.loads((contract.PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest() != before['sha256']:
        raise ValueError('original project history bytes changed')
    for block in re.findall(r'```bash\n(.*?)```',(contract.PACKAGE/'README.md').read_text(encoding='utf-8'),re.S):
        subprocess.run([bash,'-n'],input=block,text=True,check=True)
    text_files = syntax+[contract.PACKAGE/'README.md',contract.PACKAGE/'run.sh',
        contract.ROOT/'run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh']
    for path in text_files:
        raw = path.read_bytes()
        if b'\r\n' in raw or any(line.rstrip() != line for line in raw.decode('utf-8').splitlines()):
            raise ValueError(f'non-LF/trailing whitespace: {path}')
    manifest = (contract.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    missing = [name for name in manifest if not (ROOT/name).is_file()
        and name != 'audit_reports/eureka_l9_22_audio_delta_logitnorm_validation.json']
    ignored = subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(manifest)+'\n',
        text=True,capture_output=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'sync files missing/ignored: {missing}; {ignored.stdout}; {ignored.stderr}')
    import torch,transformers
    import test_eureka_hybrid_options_answer as tests
    if code_identity() != starting_identity:raise ValueError('source changed during validation')
    report = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-started,
        errors=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures],
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__),
        recipe=contract.RECIPE,geometry=contract.geometry(272824),new_parameters=expected_parameters(),
        new_parameter_total=sum(expected_parameters().values()),tested_code_identity=contract.code_identity(),
        resume_comparisons=tests.LAST_RESUME_COMPARISONS,
        delivery_checks=dict(python310_sources=len(syntax),sync_paths=len(manifest),
            protected_sources=len(parents),original_RM_tail_preserved=True),
        protected_sources_unchanged=not changed,production_weights='NOT_LOADED',cuda='NOT_RUN',
        vc='FIXTURE_ONLY',fixtures='Full native tokenizer/template and WAV; real small Qwen3-28/Whisper2/MoE. '
        'Gloo resume uses explicit two-rank small geometry. CPU torchaudio ABI adapter is test-only.')
    out = ROOT/'audit_reports/eureka_l9_22_audio_delta_logitnorm_validation.json'
    out.parent.mkdir(exist_ok=True)
    history=json.loads(out.read_text(encoding='utf-8')).get('runs',[]) if out.exists() else []
    if out.exists() and not history:
        old=json.loads(out.read_text(encoding='utf-8'))
        history=[{k:old[k] for k in ('status','tests','skipped','seconds','errors','tested_code_identity')}]
    report['runs']=history+[{k:report[k] for k in ('status','tests','skipped','seconds','errors','tested_code_identity')}]
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','errors','tested_code_identity')},ensure_ascii=False))
    return int(report['status'] != 'PASS_LOCAL_CPU')


if __name__ == '__main__':
    raise SystemExit(main())
