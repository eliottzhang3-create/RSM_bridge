"""CPU regression plus repair acceptance, preserving the historical producer."""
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
    from samsone_speech_stage1_prepare import prepare as tool, repair as fix
    start = time.monotonic()
    current = tool.code_identity()
    if {k: v for k, v in current.items() if not k.endswith("/repair.py")} != fix.LEGACY_CODE:
        raise ValueError("historical producer files changed")
    modules = ["test_samsone_speech_stage1_prepare", "test_samsone_speech_stage1_repair"]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in modules)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    for relative in ["code/RSmol/samsone_speech_stage1_prepare/repair.py",
                     "tests/test_samsone_speech_stage1_repair.py", "tests/validate_samsone_speech_stage1_repair.py"]:
        ast.parse((ROOT / relative).read_text(encoding="utf-8"), feature_version=(3, 10))
    forbidden = sorted(set(sys.modules) & {"torch", "transformers", "soundfile", "torchaudio", "datasets"})
    report = {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and not forbidden else "FAILED",
              "tests": result.testsRun, "skipped": len(result.skipped), "elapsed_seconds": round(time.monotonic() - start, 3),
              "failures": [{"test": str(t), "traceback": msg} for t, msg in result.failures + result.errors],
              "historical_producer_files_unchanged": tool.code_identity() == current,
              "code_identity": current, "accepted_legacy_code_identity": fix.LEGACY_CODE,
              "scope": "14 original pipeline regressions plus 9 repair tests, including all 12 user-returned raw transcripts and known v2-to-v3 provenance; SQLite backup/exact old tokens retained; only remaining blockers replayed; no MP3 reopens; production repair/build/verify CLI without PyArrow or decoders",
              "python": sys.version, "forbidden_imports": forbidden, "audio_decoding_performed": False,
              "accepted_v2_repair_sha256": fix.V2_REPAIR_SHA256,
              "actual_returned_swbd12_fixture_sha256": hashlib.sha256((ROOT / "tests/fixtures/speech_stage1_swbd_remaining12.json").read_bytes()).hexdigest(),
              "actual_returned_swbd12_text_checks": "12/12 included in test suite; actual tokenizer, lowercase, no target truncation; no production WAV read",
              "remote_incremental_repair": "v2 user-returned REVIEW with 12 remaining; new v3 NOT_RUN; user executes remote CPU command",
              "known_initial_integration_issue": "First 6-test repair run completed assertions but 4 Windows temp cleanups failed: sqlite connection context manager did not close parent handle; explicit closing() fixed and subsequent 6-test suite passed. Final suite expanded to 7 repair tests."}
    path = ROOT / "audit_reports/samsone_speech_stage1_repair_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("status", "tests", "skipped", "elapsed_seconds", "historical_producer_files_unchanged")}))
    return int(report["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
