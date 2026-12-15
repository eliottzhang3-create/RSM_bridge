"""Run CPU acceptance and a small export of the real local AURAL downloads."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def real_sample_export():
    import pyarrow.parquet as pq
    from aural_data_prepare import prepare as tool
    from test_aural_data_prepare import fixture

    base = Path(r"C:\Xlance\assets\speechdata\AURAL")
    roots = {"EmotionCOT": base / "EmotionCOT", "HumanSpeech_en": base / "HumanSpeech_en",
             "LIME": base / "LIME/data/LIME_en"}
    if not all(root.is_dir() for root in roots.values()):
        raise RuntimeError("local real sample assets missing; do not claim real sample acceptance")
    records = {}
    for name, root in roots.items():
        p = sorted(root.glob("*.parquet"))[0]
        with pq.ParquetFile(p) as parquet:
            records[name] = next(parquet.iter_batches(batch_size=3)).to_pylist()
    parent = ROOT / "audit_reports/.aural_prepare_test_tmp"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="real-sample-", dir=parent) as folder:
        assert ROOT in Path(folder).resolve().parents
        source, output, expected, originals = fixture(folder, records)
        with redirect_stdout(io.StringIO()):
            summary = tool.prepare(source, output, expected=expected, batch_size=2, progress_every=0)
            checked = tool.verify_dataset(output, progress_every=0)
        saved = list(tool.read_jsonl(output / "metadata.jsonl"))
        for actual, (_, _, _, original) in zip(saved, originals):
            if any(actual[k] != original[k] for k in tool.TEXT_FIELDS):
                raise ValueError("real sample original metadata differs")
            if (output / actual["audio"]["path"]).read_bytes() != original["audio"]["bytes"]:
                raise ValueError("real sample encoded FLAC differs")
        if summary != checked or len(saved) != 9:
            raise ValueError("real sample complete coverage failed")
    return {"status": "PASS_LOCAL_REAL_SAMPLE", "sampled_rows": 9,
            "dataset_rows": summary["dataset_rows"], "all_encoded_audio_and_text_equal": True,
            "audio_decoding_performed": False, "scope": "3 rows per actual local dataset, re-sharded into temporary real Parquet fixtures"}


def main():
    start = time.monotonic()
    from aural_data_prepare import prepare as tool
    suite = unittest.defaultTestLoader.loadTestsFromName("test_aural_data_prepare")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    real = {"status": "NOT_RUN"}
    if result.wasSuccessful():
        real = real_sample_export()
    package = ROOT / "code/RSmol/aural_data_prepare"
    files = [*package.glob("*.py"), ROOT / "tests/test_aural_data_prepare.py", Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
        if any(line.rstrip() != line for line in path.read_text(encoding="utf-8").splitlines()):
            raise ValueError(f"trailing whitespace: {path}")
    forbidden = sorted(set(sys.modules) & {"torch", "transformers", "soundfile", "torchaudio", "datasets"})
    status = "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and not forbidden and real["status"] == "PASS_LOCAL_REAL_SAMPLE" else "FAILED"
    report = {"status": status, "tests": result.testsRun, "skipped": len(result.skipped),
              "elapsed_seconds": round(time.monotonic() - start, 3),
              "failures": [{"test": str(t), "traceback": trace} for t, trace in result.failures + result.errors],
              "real_sample": real, "python": sys.version, "preparation_code_sha256": tool.code_sha256(),
              "forbidden_modules_imported": forbidden, "audio_decoding_performed": False,
              "remote_full_export": "NOT_RUN; user executes CPU command on remote Linux",
              "synthetic_audio": "STREAMINFO headers plus opaque bytes; waveform decoding not tested",
              "gpu_submission": "NOT_RUN", "python310_syntax_files": len(files)}
    report_path = ROOT / "audit_reports/aural_data_prepare_validation.json"
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        report["previous_runs"] = previous.get("previous_runs", []) + [{k: v for k, v in previous.items() if k != "previous_runs"}]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    entries = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    if any(not (ROOT / entry).is_file() for entry in entries):
        raise ValueError("sync file missing")
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(entries) + "\n",
                             text=True, capture_output=True, cwd=ROOT)
    if ignored.returncode != 1 or ignored.stdout:
        raise ValueError("sync file ignored: " + ignored.stdout + ignored.stderr)
    subprocess.run(["git", "diff", "--check"], check=True, cwd=ROOT)
    print(json.dumps({"status": status, "tests": result.testsRun, "real_sample_rows": real.get("sampled_rows", 0),
                      "audio_decoding_performed": False, "elapsed_seconds": report["elapsed_seconds"]}))
    return int(status != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
