"""Run both suites; preserve explicit skips/failures instead of GPU claims."""
import argparse
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-tensors', action='store_true')
    parser.add_argument('--dependency-dir', type=Path, help='existing local CPU dependency directory')
    args = parser.parse_args()
    if args.dependency_dir:
        sys.path.insert(0, str(args.dependency_dir.resolve()))
    suite = unittest.TestSuite()
    for pattern in ('test_mizar_ced_loop_exit_analysis.py', 'test_mizar_ced_loop_exit_sources.py',
                    'test_mizar_ced_loop_exit_analysis_tensor.py'):
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern=pattern))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed = result.wasSuccessful() and not (args.require_tensors and result.skipped)
    report = {'status': 'PASS_LOCAL' if passed else 'FAILED', 'tests': result.testsRun,
        'failures': [{'test': str(test), 'traceback': detail} for test, detail in result.failures],
        'errors': [{'test': str(test), 'traceback': detail} for test, detail in result.errors],
        'skipped': [{'test': str(test), 'reason': reason} for test, reason in result.skipped],
        'require_tensors': args.require_tensors,
        'scope': 'real_small_CPU_Llama_synthetic_inputs_and_explicit_synthetic2000_export_not_production_GPU',
        'production_weights_audio_CUDA_vc': 'NOT_RUN'}
    directory = ROOT/'audit_reports'
    directory.mkdir(exist_ok=True)
    (directory/'mizar_ced_loop_exit_analysis_validation.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
