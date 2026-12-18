"""Offline CPU verification; no production checkpoint/audio/CUDA/vc."""
import argparse
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dependency-dir', type=Path)
    args = parser.parse_args()
    if args.dependency_dir:
        sys.path.insert(0, str(args.dependency_dir.resolve()))
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test_mizar_ced_native_slots*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {'status': 'PASS_LOCAL' if result.wasSuccessful() and not result.skipped else 'FAILED',
        'tests': result.testsRun, 'skipped': [str(test) for test, reason in result.skipped],
        'failures': [{'test': str(test), 'traceback': detail} for test, detail in result.failures],
        'errors': [{'test': str(test), 'traceback': detail} for test, detail in result.errors],
        'production_checkpoint_audio_CUDA_vc': 'NOT_RUN',
        'scope': 'real_small_CPU_Llama_and_explicit_synthetic_or_mock_fixtures'}
    path = ROOT/'audit_reports/mizar_ced_native_slots_validation.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    return 0 if report['status'] == 'PASS_LOCAL' else 1


if __name__ == '__main__':
    raise SystemExit(main())
