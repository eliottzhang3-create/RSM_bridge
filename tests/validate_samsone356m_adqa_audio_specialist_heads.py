"""Local CPU acceptance; no installs, remote checkpoint, CUDA or scheduler execution."""
import argparse
import ast
import json
from pathlib import Path
import sys
import time
import unittest
from validate_samsone356m_layer_reversion import bootstrap

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir', type=Path, action='append', default=[])
    p.add_argument('--test')
    a = p.parse_args(); bootstrap(a.dependency_dir)
    import torch, transformers
    torch.set_num_threads(1)
    started = time.monotonic()
    suite = (unittest.defaultTestLoader.loadTestsFromName(a.test) if a.test else
             unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test_samsone356m_adqa_audio_specialist_heads.py'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = [*(ROOT/'code/RSmol/samsone356m_adqa_audio_specialist_heads').glob('*.py'),
             ROOT/'tests/test_samsone356m_adqa_audio_specialist_heads.py', Path(__file__)]
    for f in files:
        ast.parse(f.read_text(encoding='utf-8'), filename=str(f), feature_version=(3, 10))
    report = dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
                  tests=result.testsRun, skipped=len(result.skipped), seconds=time.monotonic()-started,
                  failures=[dict(test=str(t), traceback=s) for t, s in result.failures+result.errors],
                  python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
                  python310_syntax=len(files), full_suite=a.test is None,
                  test_only_torchaudio_abi_adapter=True,
                  evidence='Real native32 BF16 Llama960/15:5 (reduced MLP), real Whisper4/384 (reduced FFN), full tokenizer, real WAV/native frontend; independent QK/full attention references; synthetic ADQA3000 and GPU/model/vc execution fixtures.',
                  production_checkpoint='REMOTE_ONLY_NOT_RUN', cuda='NOT_RUN', vc='MOCK_ONLY')
    path = ROOT/'audit_reports/samsone356m_adqa_audio_specialist_validation.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        report['history'] = old.pop('history', [])+[old]
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(report))
    return int(report['status'] != 'PASS_LOCAL_CPU')


if __name__ == '__main__':
    raise SystemExit(main())
