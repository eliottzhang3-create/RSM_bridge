"""Offline CPU acceptance for full generation and the unchanged pilot contracts."""
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/RSmol'))
from audiomcq_cot3 import common as b
from audiomcq_cot3_full_4x4090 import common as c


def main():
    suite = unittest.TestSuite()
    for pattern in ('test_audiomcq_cot3.py', 'test_audiomcq_cot3_full_4x4090.py'):
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern=pattern))
    stream, started = io.StringIO(), time.monotonic()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = dict(status='LOCAL_CPU_PASS' if result.wasSuccessful() and not result.skipped else 'LOCAL_CPU_FAILED',
        timestamp_utc=datetime.now(timezone.utc).isoformat(), tests=result.testsRun, failures=len(result.failures),
        errors=len(result.errors), skipped=len(result.skipped), seconds=time.monotonic() - started,
        source_identity=c.identity(), python=sys.version, output=stream.getvalue(),
        test_sources={p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                      for p in (Path(__file__), ROOT / 'tests/test_audiomcq_cot3_full_4x4090.py',
                                ROOT / 'tests/test_audiomcq_cot3.py', ROOT / 'tests/validate_audiomcq_cot3.py')},
        actual_checks=['official local Qwen tokenizer/template and Samsone full native tokenizer',
                       'CPU audit, four task shards, full pipeline, exact ordered coverage, sealed artifacts',
                       'content retry/failure isolation/truncation, immutable batch interruption/resume',
                       'failed-only repair in a new run with byte-identical reused successful parent rows',
                       'left padding/mask/common input width/per-row EOS/PAD interface and OOM split behavior',
                       'four scheduler device isolation, peer termination, single vc submit and Bash entrypoints'],
        fixture_boundaries=['generated text and model/CUDA calls are interface fixtures; no production Qwen forward',
                            'vc/conda/python shell interfaces are fixtures; no submission or package installation',
                            'metadata are synthetic; local Qwen shards inspected only by existing size/mtime inventory'],
        remote_gpu='NOT_EXECUTED', remote_full_metadata='NOT_EXECUTED', packages_installed=False)
    path = ROOT / 'audit_reports/audiomcq_cot3_full_4x4090_validation.json'
    if path.exists():
        previous = b.read_json(path)
        report['previous_runs'] = [*previous.get('previous_runs', []), {k: v for k, v in previous.items() if k != 'previous_runs'}]
    b.write_json(path, report)
    print(stream.getvalue())
    print({k: report[k] for k in ('status', 'tests', 'failures', 'errors', 'skipped', 'seconds')})
    return int(report['status'] != 'LOCAL_CPU_PASS')


if __name__ == '__main__': raise SystemExit(main())
