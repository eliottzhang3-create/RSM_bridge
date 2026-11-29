"""Local CPU acceptance; production weights/audio, CUDA and real vc are excluded."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    sys.path[:0] = [str(x.resolve()) for x in args.dependency_dir]+[str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    definition = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    sys.modules['code'] = module
    original = importlib.util.find_spec
    def find(name, *args, **kwargs):
        return None if name == 'torchaudio.lib._torchaudio' else original(name, *args, **kwargs)
    # Only this test process adapts the existing Torch2.15/Torchaudio2.9
    # native extension mismatch. Production requires genuine imports/decoding.
    with patch('importlib.util.find_spec', find):
        import torchaudio
    import torch, transformers
    start = time.monotonic()
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test_samsone_stage1.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    syntax_files = [*(ROOT/'code/RSmol/samsone_stage1').rglob('*.py'), ROOT/'tests/test_samsone_stage1.py']
    for path in syntax_files:
        ast.parse(path.read_text(encoding='utf-8'), feature_version=(3,10))
    run = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
               tests=result.testsRun, skipped=len(result.skipped), seconds=time.monotonic()-start,
               failures=[dict(test=str(t), traceback=s) for t,s in result.errors+result.failures])
    path = ROOT/'audit_reports/samsone_stage1_validation.json'
    report = json.loads(path.read_text()) if path.exists() else {'validation_runs':[]}
    report['validation_runs'].append(run)
    report.update(latest=run, versions=dict(python=sys.version, torch=torch.__version__,
                                         transformers=transformers.__version__, torchaudio=getattr(torchaudio,'__version__','unknown')),
                  production_checkpoint='NOT_RUN_REMOTE_ONLY', production_torchcodec='NOT_REQUIRED_EXPLICIT_SOUNDFILE_BACKEND',
                  cuda='NOT_RUN', remote_environment='NOT_VERIFIED', vc_submission='MOCK_ONLY',
                  fixtures='Real CPU Llama/AudioLM/projector/checkpoint and SoundFile decode/torchaudio resample/native mono/crop/frontend. Tiny encoder/tokenizer/some audio features are explicit model fixtures. No TorchCodec stub; no production GPU PASS claimed.',
                  syntax_python310_files=len(syntax_files), test_only_audio_extension_adapter=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(run))
    return int(run['status'] != 'PASS_LOCAL_CPU')


if __name__ == '__main__':raise SystemExit(main())
