"""Offline CPU acceptance, real local metadata sampling, source preservation."""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main():
    from samsone_speech_stage1_prepare import prepare as tool
    start = time.monotonic()
    protected = [*sorted((ROOT / "code/RSmol/aural_data_prepare").glob("*.py")),
                 ROOT / "code/RSmol/samsone356m_s2_full_finetune/contract.py",
                 ROOT / "code/RSmol/samsone356m_s2_full_finetune/model.py",
                 ROOT / "code/RSmol/samsone356m_s2_full_finetune/train.py"]
    before = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("test_samsone_speech_stage1_prepare"))
    import pyarrow.parquet as pq
    from samsone_speech_stage1_prepare.prompts import ASR_PROMPTS, PARALINGUISTIC_PROMPTS
    local = Path(r"C:\Xlance\assets\speechdata\Para\data")
    sample = {"status": "NOT_AVAILABLE", "scope": "remote production audio not available locally"}
    if local.is_dir():
        encoder = tool.TextEncoder()
        counts, maxima = Counter(), Counter()
        for p in sorted(local.glob("train_scaled-*.parquet")):
            with pq.ParquetFile(p) as parquet:
                fields = ["source", "relative_audio_path", "text_description", "duration", "speakerid"]
                for r in next(parquet.iter_batches(batch_size=25, columns=fields)).to_pylist():
                    index, caption = tool.admit_para_metadata(r)
                    key = "paraspeechcaps:" + r["relative_audio_path"]
                    encoded = tool.within_length(encoder.encode("paraspeechcaps", key, caption, 1234))
                    counts["real_para_rows_checked"] += 1
                    maxima["total_tokens"] = max(maxima["total_tokens"], encoded["total_tokens"])
        sample = {"status": "PASS_LOCAL_METADATA", **dict(counts), "maximum_tokens": dict(maxima),
                  "scope": "first 25 actual local metadata rows from each train_scaled shard, no audio reads"}
    files = [*(ROOT / "code/RSmol/samsone_speech_stage1_prepare").glob("*.py"),
             ROOT / "tests/test_samsone_speech_stage1_prepare.py", Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    forbidden = sorted(set(sys.modules) & {"torch", "transformers", "soundfile", "torchaudio", "datasets"})
    after = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    passed = result.wasSuccessful() and not result.skipped and not forbidden and before == after
    report = {"status": "PASS_LOCAL_CPU" if passed else "FAILED", "tests": result.testsRun,
              "skipped": len(result.skipped), "elapsed_seconds": round(time.monotonic() - start, 3),
              "failures": [{"test": str(t), "traceback": msg} for t, msg in result.failures + result.errors],
              "local_actual_metadata": sample, "code_identity": tool.code_identity(),
              "protected_existing_files_unchanged": before == after, "protected_sha256": before,
              "python": sys.version, "pyarrow": __import__("pyarrow").__version__,
              "tokenizers": __import__("tokenizers").__version__, "forbidden_imports": forbidden,
              "python310_syntax_files": len(files), "asr_prompts": len(ASR_PROMPTS),
              "paralinguistic_prompts": len(PARALINGUISTIC_PROMPTS),
              "audio_decode": "NOT_RUN_BY_DESIGN", "synthetic_mpeg": "headers plus opaque payload, not claimed decodable",
              "remote_admission_and_400k_manifest": "NOT_RUN; user runs audit then build on remote Linux"}
    report_path = ROOT / "audit_reports/samsone_speech_stage1_prepare_validation.json"
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("status", "tests", "skipped", "elapsed_seconds", "protected_existing_files_unchanged")}))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
