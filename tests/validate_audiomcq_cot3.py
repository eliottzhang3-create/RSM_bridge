"""Run the independent CPU suite and preserve evidence, including prior failures."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/RSmol'))
from audiomcq_cot3 import common as c


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_audiomcq_cot3.py')
    start = time.monotonic()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = dict(
        status='LOCAL_CPU_PASS' if result.wasSuccessful() and not result.skipped else 'LOCAL_CPU_FAILED',
        timestamp_utc=datetime.now(timezone.utc).isoformat(), python=sys.version, platform=platform.platform(),
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        seconds=time.monotonic() - start, source_identity=c.source_identity(), output=stream.getvalue(),
        test_sources={p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                      for p in (Path(__file__), ROOT / 'tests/test_audiomcq_cot3.py')},
        actual_checks=['stdlib audit/verify in Python -S without ML libraries',
                       'seven-source synthetic JSONL streaming, offsets, SHA, schema, diagnostics and stable selection',
                       'v2 authorized answer-choice mismatch filtering: 56 rows traced/excluded, original bytes unchanged; other schema errors still fail',
                       'removed_final_sentence is informational: quote/period differences and step overlap accepted; nonstring still rejected',
                       'complete official 49152 base tokenizer and 34111 Samsone map',
                       'normalization parity with existing native preprocessing; exact first-60 body IDs',
                       'production pilot orchestration with injected generations: 20 rows, validation retry, failures, 7+13 resume',
                       'journal corruption/identity/progress/source-metadata checks and completed-run zero generation',
                       'real Bash entrypoints/quoting/CPU CUDA hiding and single-GPU vc command resources',
                       'Python 3.10 AST and five Bash syntax checks'],
        fixture_boundaries=['Qwen generations and torch/model/CUDA interface are fixtures; no Qwen forward executed',
                            'small model inventory is a filename/stat fixture, not a loadable checkpoint',
                            'conda/python installer/vc are fixtures; no environment cloned or package installed',
                            'seven-source metadata fixture is not the remote AudioMCQ dataset'],
        production_metadata_audit='USER_REPORTED_V1: 571118 rows, 56 answer-choice mismatch errors; v2 not run remotely',
        production_qwen_gpu='USER_REPORTED pilot20: 19 OK, 1 failed twice on exact suffix punctuation; no local GPU execution',
        remote_submissions=0, packages_installed=False,
        initial_attempts=[dict(status='SANDBOX_PERMISSION_FAILURE', detail='WinError 5 inside newly created TemporaryDirectory'),
                          dict(status='TEST_FAILURE', tests=30, failures=1, errors=1,
                               detail='Fixed missing zero error counter in report and UTF-8 journal read in test')])
    path = ROOT / 'audit_reports/audiomcq_cot3_validation.json'
    if path.exists():
        previous = c.read_json(path)
        report['previous_runs'] = [*previous.get('previous_runs', []),
                                   {k: v for k, v in previous.items() if k != 'previous_runs'}]
    c.write_json(path, report)
    print(stream.getvalue())
    print(json.dumps({k: report[k] for k in ('status', 'tests', 'failures', 'errors', 'skipped', 'seconds')}))
    return int(report['status'] != 'LOCAL_CPU_PASS')


if __name__ == '__main__':
    raise SystemExit(main())
