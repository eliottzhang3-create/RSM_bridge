"""Offline CPU tests. The optional audio ABI shim is confined to this validator."""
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


def bootstrap(dependencies=()):
    sys.path[:0] = [str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    # Append so the existing venv's Torch/NumPy keep priority.
    for path in dependencies:
        sys.path.append(str(Path(path).resolve()))
    definition = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    sys.modules['code'] = module
    original = importlib.util.find_spec
    def find(name, *args, **kw):
        return None if name == 'torchaudio.lib._torchaudio' else original(name, *args, **kw)
    with patch('importlib.util.find_spec', find):
        import torchaudio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    parser.add_argument('--pattern', default='test_samsone356m_layer_reversion.py')
    args = parser.parse_args()
    bootstrap(args.dependency_dir)
    import torch, transformers, soundfile
    started = time.monotonic()
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern=args.pattern)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    paths = [*(ROOT/'code/RSmol/samsone356m_layer_reversion').glob('*.py'),
             ROOT/'tests/test_samsone356m_layer_reversion.py',
             ROOT/'tests/samsone356m_layer_reversion_fixture.py', Path(__file__)]
    for path in paths:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3,10))
    report = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
                  tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                  elapsed_seconds=time.monotonic()-started, python=sys.version, torch=torch.__version__,
                  transformers=transformers.__version__, soundfile=soundfile.__version__, python310_syntax=len(paths),
                  limitations='Tiny real native32 numerics; synthetic MMAR/model/GPU/production admission and vc fixtures. No production checkpoints, CUDA or real accuracy.',
                  test_only_audio_abi_adapter=True,
                  identity_regression='Real Llama/Whisper config integer id2label keys; JSON write/read/claim; four fresh worker.main processes with explicit GPU/model stubs; true mismatch diagnostics')
    destination = ROOT/'audit_reports/samsone356m_layer_reversion_validation.json'
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        previous = json.loads(destination.read_text(encoding='utf-8'))
        report['history'] = previous.pop('history', [])+[previous]
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['status']=='PASS_LOCAL_CPU' else 1


if __name__ == '__main__':
    raise SystemExit(main())
