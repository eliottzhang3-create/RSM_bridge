"""Isolated offline CPU acceptance; no production tensor loading or GPU submission."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

def main():
    sys.path[:0] = [str(ROOT/'.eureka_test_deps'), str(ROOT/'.hrm_test_runtime/audio_packages'),
                   str(ROOT/'code/RSmol'), str(ROOT/'tests')]
    spec = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); sys.modules['code'] = module
    original = importlib.util.find_spec
    with patch('importlib.util.find_spec', lambda name, *a, **k:
               None if name == 'torchaudio.lib._torchaudio' else original(name, *a, **k)):
        import torchaudio
    import torch, transformers
    torch.set_num_threads(1)
    assert transformers.__version__ == '4.57.6'
    start = time.monotonic()
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test_eureka_eval.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = [*(ROOT/'code/RSmol/eureka_audio').rglob('*.py'),
             *(ROOT/'code/RSmol/eureka_stage1').glob('*.py'),
             *(ROOT/'code/RSmol/eureka_eval').glob('*.py'),
             Path(__file__), ROOT/'tests/test_eureka_eval.py']
    for file in files:
        ast.parse(file.read_text(encoding='utf-8'), feature_version=(3, 10))
    report = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
                  tests=result.testsRun, skipped=len(result.skipped), seconds=time.monotonic()-start,
                  failures=[dict(test=str(t), traceback=s) for t,s in result.errors+result.failures],
                  versions=dict(python=sys.version, torch=torch.__version__, transformers=transformers.__version__),
                  production_weights='HEADERS_ONLY_NO_PRODUCTION_TENSORS', cuda='NOT_RUN', vc='FIXTURE_ONLY',
                  test_only_torchaudio_extension_adapter=True,
                  test_only_processor_image_video_components_absent=True,
                  fixtures='Small real Eureka/Qwen3/Whisper SDPA model; real template/tokenizer and native audio. '
                           'Model generation/full benchmark artifact admission are explicit fixtures in 1000-row scorer tests.')
    (ROOT/'audit_reports').mkdir(exist_ok=True)
    (ROOT/'audit_reports/eureka_eval_validation.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(report, ensure_ascii=False))
    return int(report['status'] != 'PASS_LOCAL_CPU')

if __name__ == '__main__':
    raise SystemExit(main())
