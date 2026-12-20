"""Local stdlib-only validation; all API answers and generation data are fixtures."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tests'), str(ROOT/'code/RSmol')]
from sdeval_judge import common as io, config as c


def main():
    before = c.source_identity(); began = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_sdeval_judge'))
    for p in [*c.PACKAGE.glob('*.py'), c.ROOT/'judge_sdeval_test_emo.py', ROOT/'tests/test_sdeval_judge.py', Path(__file__)]:
        ast.parse(p.read_text(encoding='utf-8'), feature_version=(3, 10))
    protected = io.read(c.PACKAGE/'parent_sources.json')
    changed = [n for n, h in protected.items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest() != h]
    imported_ml = [n for n in ('torch', 'transformers', 'soundfile', 'torchaudio', 'numpy', 'openai') if n in sys.modules]
    stable = before == c.source_identity()
    report = dict(status='PASS_LOCAL_STDLIB_CPU' if result.wasSuccessful() and not result.skipped and not changed and not imported_ml and stable else 'FAILED',
        tests=result.testsRun, skipped=len(result.skipped), seconds=round(time.monotonic()-began, 3), source_stable=stable,
        source_sha256=io.sha(before), protected_files=len(protected), changed_protected_files=changed, imported_ml=imported_ml,
        errors=[dict(test=str(t), traceback=v) for t, v in result.errors+result.failures], python310_ast='PASS',
        scope='Real stdlib JSON/files/SHA/locks/fsync/journal, official source prompt/parser, CLI and urllib Request/HTTPError code. All generation artifacts, completed checkpoints, transport responses and2578 scores are explicit synthetic/mocked fixtures; no real paid API or production score.',
        production=dict(remote_artifacts='NOT_READ_LOCALLY', relay_requests='NOT_SENT', paid_calls=0, model_loaded=False, audio_read=False, gpu_used=False))
    io.write(ROOT/'audit_reports/sdeval_judge_validation.json', report)
    print(json.dumps(report), flush=True)
    return int(report['status'] != 'PASS_LOCAL_STDLIB_CPU')


if __name__ == '__main__':
    raise SystemExit(main())
