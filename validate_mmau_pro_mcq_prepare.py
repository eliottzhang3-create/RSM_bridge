"""Offline CPU validation of the isolated MMAU-Pro MCQ preparation package."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT/'code/RSmol/mmau_pro_mcq_prepare'


def hashes(paths, normalize=False):
    result = {}
    for path in paths:
        raw = path.read_bytes()
        if normalize:
            raw = raw.replace(b'\r\n', b'\n')
        result[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return result


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT/'audit_reports/mmau_pro_mcq_prepare_validation.json')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    started = time.monotonic()
    paths = sorted([*PACKAGE.glob('*.py'), ROOT/'code/RSmol/prepare_mmau_pro_mcq_manifest.py',
                    ROOT/'tests/test_mmau_pro_mcq_prepare.py', Path(__file__).resolve()])
    before = hashes(paths)
    expected = json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
    protected_paths = [ROOT/name for name in expected]
    protected_before = hashes(protected_paths)
    checks = {}
    failures = []
    try:
        for path in paths:
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3, 10))
        checks['python310_ast'] = True
    except Exception as error:
        checks['python310_ast'] = False
        failures.append(str(error))
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test_mmau_pro_mcq_prepare.py')
    captured, log = io.StringIO(), io.StringIO()
    with redirect_stdout(captured):
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    checks['tests_passed_zero_skips'] = result.wasSuccessful() and result.testsRun > 0 and not result.skipped
    checks['tested_sources_stable'] = before == hashes(paths)
    checks['protected_17_sources_unchanged'] = protected_before == expected == hashes(protected_paths)
    checks['copied_io_byte_identical'] = (PACKAGE/'io_utils.py').read_bytes() == (ROOT/'code/RSmol/mizar_s3_data_prepare/io_utils.py').read_bytes()
    checks['no_model_or_audio_stack_imported'] = not any(
        name.split('.')[0] in {'torch', 'torchaudio', 'transformers', 'soundfile'} for name in sys.modules)
    report = dict(status='VALIDATING', utc=datetime.now(timezone.utc).isoformat(),
        environment=dict(python=sys.version, platform=platform.platform(),
            pyarrow=getattr(sys.modules.get('pyarrow'), '__version__', None)),
        tests=dict(run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                   skipped=len(result.skipped), log=log.getvalue(), stdout=captured.getvalue()),
        checks=checks, errors=failures, source_sha256_lf=hashes(paths, normalize=True),
        protected_local_raw_sha256=protected_before,
        scope=dict(real='PyArrow Parquet, filesystem/WAV stat, ZIP central directory, subprocess CLI, output locks/publication',
                   synthetic='5305-row full scan and all question/audio/ZIP fixtures; no production dataset',
                   production_manifest_generated=False, production_audio_decode_verified=False,
                   remote_executed=False, gpu_used=False, model_loaded=False, scoring_run=False))
    # Materialize this report before checking its inclusion in the delivery list.
    save(args.report, report)
    sync_paths = (PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    checks['sync_paths_exist'] = all((ROOT/name).is_file() for name in sync_paths)
    checks['sync_paths_unique'] = len(sync_paths) == len(set(sync_paths))
    report['sync_path_count'] = len(sync_paths)
    for name, command, stdin, accepted in (
        ('sync_paths_not_ignored', ['git', 'check-ignore', '--stdin'], '\n'.join(sync_paths)+'\n', {1}),
        ('git_diff_check', ['git', 'diff', '--check', '--', *sync_paths], None, {0}),
    ):
        completed = subprocess.run(command, cwd=ROOT, input=stdin, capture_output=True, text=True, encoding='utf-8')
        checks[name] = completed.returncode in accepted
        if not checks[name]:
            failures.append(name+': '+completed.stdout+completed.stderr)
    report['seconds'] = round(time.monotonic()-started, 3)
    report['status'] = 'PASS' if all(checks.values()) and not failures else 'FAIL'
    save(args.report, report)
    print(log.getvalue(), end='')
    print(json.dumps(dict(status=report['status'], tests=result.testsRun, skipped=len(result.skipped),
        seconds=report['seconds'], report=str(args.report)), ensure_ascii=False))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
