"""Offline CPU acceptance for exact byte slicing and final staging manifests."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main():
    from samsone_speech_stage1_audio import materialize as tool
    protected = [*sorted((ROOT / "code/RSmol/aural_data_prepare").glob("*.py")),
                 *sorted((ROOT / "code/RSmol/samsone_speech_stage1_prepare").glob("*.py")),
                 ROOT / "code/RSmol/samsone356m_s2_full_finetune/contract.py",
                 ROOT / "code/RSmol/samsone356m_s2_full_finetune/model.py",
                 ROOT / "code/RSmol/samsone356m_s2_full_finetune/train.py"]
    before = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("test_samsone_speech_stage1_audio"))
    files = [*sorted((ROOT / "code/RSmol/samsone_speech_stage1_audio").glob("*.py")),
             ROOT / "tests/test_samsone_speech_stage1_audio.py", Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    after = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    forbidden = sorted(set(sys.modules) & {"torch", "transformers", "soundfile", "torchaudio", "datasets", "librosa", "av", "audioread"})
    passed = result.wasSuccessful() and not result.skipped and before == after and not forbidden
    report = {"status": "PASS_LOCAL_CPU" if passed else "FAILED", "tests": result.testsRun,
              "skipped": len(result.skipped), "elapsed_seconds": round(time.monotonic() - started, 3),
              "failures": [{"test": str(t), "traceback": msg} for t, msg in result.failures + result.errors],
              "protected_existing_files_unchanged": before == after, "protected_sha256": before,
              "code_identity": tool.code_identity(), "python310_syntax_files": len(files),
              "forbidden_imports": forbidden, "python": sys.version,
              "audio_decoding_performed": False,
              "scope": "Real sealed synthetic Stage-1 audit/build fixture, nonzero PCM byte ranges and native frame formats, odd RIFF padding, mapping/offset/reference coverage, unique actual staging bytes, interruption/resume/read-only reuse, corruption/source mutation/path/lock rejection. Production CLI guarded against PyArrow/tokenizers/NumPy/ML/decoder imports.",
              "remote_audio_materialization": "NOT_RUN_LOCALLY; production data live on remote Linux; user executes delivered CLI",
              "expected_remote_unique_files": {"swbd": 240000, "paraspeechcaps": 120000, "dailytalk": 21227, "total": 381227},
              "actual_remote_staging_total_bytes": None}
    path = ROOT / "audit_reports/samsone_speech_stage1_audio_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("status", "tests", "skipped", "elapsed_seconds", "protected_existing_files_unchanged")}))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
