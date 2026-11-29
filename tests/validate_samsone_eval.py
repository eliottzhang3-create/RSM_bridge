"""Offline CPU acceptance for full evaluation plus the validated stage-one runtime."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = p.parse_args()
    sys.path[:0] = [str(x.resolve()) for x in args.dependency_dir]+[str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    definition = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    sys.modules['code'] = module
    original = importlib.util.find_spec
    def find(name, *a, **kw):
        return None if name == 'torchaudio.lib._torchaudio' else original(name, *a, **kw)
    # Existing local CPU Torch/torchaudio versions differ. This avoids an unused
    # native extension only in the acceptance process, never in production.
    with patch('importlib.util.find_spec', find):
        import torchaudio
    import torch, transformers, soundfile
    start = time.monotonic()
    suite = unittest.TestSuite()
    for pattern in ('test_samsone_stage1.py', 'test_samsone_eval.py'):
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern=pattern))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = [* (ROOT/'code/RSmol/samsone_eval').rglob('*.py'),
             ROOT/'tests/test_samsone_eval.py', ROOT/'tests/validate_samsone_eval.py']
    for f in files:
        ast.parse(f.read_text(encoding='utf-8'), feature_version=(3,10))
    run = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
               tests=result.testsRun, skipped=len(result.skipped), seconds=time.monotonic()-start,
               failures=[dict(test=str(t), traceback=s) for t,s in result.errors+result.failures])
    path = ROOT/'audit_reports/samsone_eval_validation.json'
    report = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run, versions=dict(python=sys.version, torch=torch.__version__,
                  transformers=transformers.__version__, torchaudio=torchaudio.__version__,
                  soundfile=soundfile.__version__, libsndfile=soundfile.__libsndfile_version__),
                  production_checkpoint='REMOTE_ONLY_NOT_RUN', cuda='NOT_RUN', vc='MOCK_ONLY',
                  full_pipeline_fixtures='Synthetic 1000-row metadata/parquet/audio; artifact admission and GPU model are explicit fixtures. Original official scorer subprocesses are real and unchanged. Stage-one suite separately exercises native CPU model/audio.',
                  syntax_python310_files=len(files), test_only_audio_extension_adapter=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(run))
    return int(run['status'] != 'PASS_LOCAL_CPU')


if __name__ == '__main__':
    raise SystemExit(main())
