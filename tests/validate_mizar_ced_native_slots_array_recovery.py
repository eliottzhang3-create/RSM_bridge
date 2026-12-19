"""Offline recovery tests plus the unchanged native small-model tensor suite."""
import argparse
import json
from pathlib import Path
import sys
import unittest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dependency-dir', type=Path)
    args = parser.parse_args()
    if args.dependency_dir:
        sys.path.insert(0, str(args.dependency_dir.resolve()))
    root = Path(__file__).resolve().parents[1]
    import test_mizar_ced_native_slots_array_recovery as recovery_tests
    import test_mizar_ced_native_slots as native_tests
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(recovery_tests),
        unittest.defaultTestLoader.loadTestsFromTestCase(native_tests.NativeTensorTests)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {'status': 'PASS_LOCAL' if result.wasSuccessful() and not result.skipped else 'FAILED',
        'tests': result.testsRun, 'skipped': [str(test) for test, reason in result.skipped],
        'failures': [{'test':str(test),'traceback':detail} for test,detail in result.failures],
        'errors': [{'test':str(test),'traceback':detail} for test,detail in result.errors],
        'scope':'real_native_small_CPU_tensor_suite_plus_explicit_synthetic2000_replay_storage_and_mock_vc',
        'production_checkpoint_audio_CUDA_vc':'NOT_RUN'}
    path = root/'audit_reports/mizar_ced_native_slots_array_recovery_validation.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    return 0 if report['status']=='PASS_LOCAL' else 1


if __name__ == '__main__':
    raise SystemExit(main())
