"""Offline CPU checks using existing dependencies; never installs or submits GPU jobs."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir', action='append', default=[])
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path[:0] = [str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    sys.path.extend(str(Path(d).resolve()) for d in a.dependency_dir)
    import torch, transformers
    torch.set_num_threads(1)
    from samsone_speech_sdeval_generation import config as c
    before = c.source_identity(); started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_samsone_speech_sdeval_generation'))
    for file in [*c.PACKAGE.glob('*.py'), Path(__file__), ROOT/'tests/test_samsone_speech_sdeval_generation.py']:
        ast.parse(file.read_text(encoding='utf-8'), feature_version=(3, 10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    bash_checks = []
    for file in [c.PACKAGE/'run.sh', c.ROOT/'run_samsone_speech_sdeval_generation_3090.sh']:
        checked = subprocess.run([bash, '-n', str(file)], capture_output=True, text=True)
        bash_checks.append(dict(path=str(file.relative_to(ROOT)), returncode=checked.returncode, stderr=checked.stderr))
    parents = c.read_json(c.PACKAGE/'parent_sources.json')
    changed = [n for n, h in parents.items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest() != h]
    report = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and not changed and before == c.source_identity() else 'FAILED',
        tests=result.testsRun, skipped=len(result.skipped), seconds=round(time.monotonic()-started, 3),
        errors=[dict(test=str(t), traceback=trace) for t, trace in result.errors+result.failures],
        protected_files=len(parents), changed_protected_files=changed, source_stable=before == c.source_identity(),
        source_sha256=c.sha(before), versions=dict(python=sys.version, torch=str(torch.__version__), transformers=transformers.__version__),
        python310_ast='PASS', bash_syntax='PASS' if all(r['returncode'] == 0 for r in bash_checks) else 'BLOCKED_OR_FAILED_SEE_DETAILS',
        bash_checks=bash_checks,
        scope='Real tiny native32 and token_gate47 FP32 CPU forward, actual four-block small Whisper inventory and producer payload after actual tensor updates; synthetic final3879 metadata and release constructor; real BPE;965-token budget using tensor-logit fixture; native combiner and first-sample controls with fixture audio/features; full2578 two-model worker runs, completed zero-generation resume,1289 tail recovery/export and vc interfaces explicit fixtures. GPU selection regression tests use mocked torch.cuda visibility/device APIs; no real CUDA execution.',
        production=dict(checkpoints='REMOTE_ONLY_NOT_RUN', full_audio='REMOTE_ONLY_NOT_RUN', soundfile='LOCAL_PERMISSION_DENIED_NOT_TESTED', cuda='NOT_RUN', vc='NOT_RUN', judge='NOT_RUN'))
    c.write_json(ROOT/'audit_reports/samsone_speech_sdeval_generation_validation.json', report)
    print(json.dumps(report), flush=True)
    return int(report['status'] != 'PASS_LOCAL_CPU')


if __name__ == '__main__':
    raise SystemExit(main())
