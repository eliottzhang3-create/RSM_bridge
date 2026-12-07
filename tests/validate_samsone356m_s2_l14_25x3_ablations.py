"""Offline CPU validation; select one isolated route or validate both in order."""
from __future__ import annotations
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('rms', 'h13', 'all'), default='all')
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    parser.add_argument('--filter', help='Optional substring selecting checks for a targeted follow-up')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.path[:0] = [str(p.resolve()) for p in args.dependency_dir] + [str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    spec = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['code'] = module
    original = importlib.util.find_spec
    with patch('importlib.util.find_spec', lambda name, *a, **kw:
               None if name == 'torchaudio.lib._torchaudio' else original(name, *a, **kw)):
        import torchaudio
    import torch, transformers
    import samsone356m_s2_ablation_checks as checks
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    statuses = []
    for mode in (('rms', 'h13') if args.variant == 'all' else (args.variant,)):
        name = checks.NAMES[mode]
        tests = importlib.import_module('test_' + name)
        def flattened(suite):
            for item in suite:
                if isinstance(item, unittest.TestSuite):
                    yield from flattened(item)
                else:
                    yield item
        suite = unittest.TestSuite([*flattened(unittest.defaultTestLoader.loadTestsFromTestCase(tests.TrainingTests)),
                                   *flattened(checks.suite(mode))])
        if args.filter:
            suite = unittest.TestSuite(t for t in flattened(suite) if args.filter in t.id())
        if not suite.countTestCases():
            raise ValueError('empty validation selection')
        started = time.monotonic()
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        package = ROOT/'code/RSmol'/name
        files = [*package.glob('*.py'), ROOT/'tests'/('test_'+name+'.py'),
                 ROOT/'tests'/(name+'_cpu_worker.py'), Path(checks.__file__), Path(__file__)]
        for path in files:
            ast.parse(path.read_text(encoding='utf-8'), feature_version=(3, 10))
        for path in (package/'run.sh', ROOT/'code/RSmol'/('run_'+name+'_3090.sh')):
            subprocess.run([bash, '-n', str(path)], check=True)
        path = ROOT/'audit_reports'/(name+'_validation.json')
        report = {'status': 'PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
            'tests': result.testsRun, 'skipped': len(result.skipped), 'seconds': time.monotonic()-started,
            'filter': args.filter, 'failures': [{'test': str(t), 'traceback': trace} for t, trace in result.errors+result.failures],
            'versions': {'python': sys.version, 'torch': str(torch.__version__), 'transformers': transformers.__version__},
            'recipe': tests.contract.RECIPE, 'tested_code_identity': tests.contract.code_identity(),
            'resume_comparisons': tests.LAST_RESUME_COMPARISONS,
            'python310_syntax_files': len(files), 'bash_scripts': 2,
            'fixtures': 'Tiny real native32 text/projector; synthetic mel/encoder and sealed S2; CPU admission init/vc/conda/CUDA are explicit fixtures. Real4-rank Gloo production execute uses test geometry4x2x8; production remains8x2x4. Test-only local torchaudio ABI adapter.',
            'production_checkpoint': 'NOT_RUN_REMOTE_ONLY', 'cuda_nccl_3090': 'NOT_RUN', 'remote_submission': 'NOT_RUN'}
        if path.exists():
            previous = json.loads(path.read_text())
            if args.filter:
                if previous['tested_code_identity'] != report['tested_code_identity']:
                    raise ValueError('targeted follow-up cannot reuse a different production code identity')
                previous.setdefault('followup_checks', []).append(report)
                stored = previous
            else:
                report['previous_runs'] = previous.get('previous_runs', []) + [{k: v for k,v in previous.items() if k != 'previous_runs'}]
                stored = report
        else:
            stored = report
        path.write_bytes((json.dumps(stored, ensure_ascii=False, indent=2)+'\n').encode())
        print(json.dumps({k: report[k] for k in ('status', 'tests', 'skipped', 'seconds', 'filter')}), flush=True)
        statuses.append(report['status'] == 'PASS_LOCAL_CPU')
    return int(not all(statuses))


if __name__ == '__main__':
    raise SystemExit(main())
