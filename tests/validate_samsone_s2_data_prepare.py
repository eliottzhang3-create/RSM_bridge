"""CPU acceptance with real audio; optional local reference metadata, no production assets."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import importlib.util
from itertools import zip_longest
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
    parser.add_argument("--dependency-dir", type=Path, action="append", default=[])
    parser.add_argument("--test-only-audio-extension-adapter", action="store_true")
    parser.add_argument("--reference-s2", type=Path)
    parser.add_argument("--reference-s3", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "audit_reports/samsone_s2_data_prepare_validation.json")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(p.resolve()) for p in args.dependency_dir] + [str(ROOT / "tests"), str(ROOT / "code/RSmol")]
    # Prevent this repository's code/ package shadowing Python's stdlib code.
    spec = importlib.util.spec_from_file_location("code", Path(sysconfig.get_path("stdlib")) / "code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["code"] = module
    if args.test_only_audio_extension_adapter:
        original = importlib.util.find_spec
        def find(name, *values, **kwargs):
            return None if name == "torchaudio.lib._torchaudio" else original(name, *values, **kwargs)
        # Existing local Torch2.15/Torchaudio2.9 fixture runtime only. Real
        # SoundFile/libsndfile and torch tensor resampling still execute.
        with patch("importlib.util.find_spec", find):
            import torchaudio
    import torch
    import torchaudio
    import soundfile
    torch.set_num_threads(1)
    started = time.monotonic()
    suite = unittest.TestSuite()
    for name in ("test_samsone_s2_data_prepare", "test_mizar_s3_data_prepare"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = [*(ROOT / "code/RSmol/samsone_s2_data_prepare").glob("*.py"),
             ROOT / "tests/test_samsone_s2_data_prepare.py", Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    subprocess.run([bash, "-n", str(ROOT / "code/RSmol/prepare_samsone_s2_data.sh")], check=True)
    run = {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped else "FAILED",
           "tests_run": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic() - started,
           "failures": [{"test": str(t), "traceback": value} for t, value in result.errors + result.failures]}
    report = {"latest": run, "versions": {"python": sys.version, "torch": torch.__version__,
              "torchaudio": torchaudio.__version__, "soundfile": soundfile.__version__,
              "libsndfile": soundfile.__libsndfile_version__},
              "test_only_audio_extension_adapter": args.test_only_audio_extension_adapter,
              "scope": "real CPU WAV/FLAC/MP3, native mono/crop/torch resample, mapping and full prepare/verify/reuse; synthetic metadata/audio fixtures; Bash conda/python interfaces explicitly simulated",
              "remote_production_s2_audio": "NOT_RUN_REMOTE_ONLY", "cuda": "NOT_RUN", "model_weights": "NOT_LOADED",
              "python310_syntax_files": len(files), "bash_syntax": "PASS"}
    if args.reference_s2:
        from mizar_s3_data_prepare.io_utils import iter_rows, sha256_file
        from samsone_s2_data_prepare.schema import EXPECTED_COUNTS, pairing_digest, text_audit, validate_s2
        counts, texts, seen = Counter(), Counter(), set()
        for row in iter_rows(args.reference_s2):
            validate_s2(row)
            if row["sample_key"] in seen:
                raise ValueError("duplicate reference S2 identity")
            seen.add(row["sample_key"])
            counts[row["source_dataset"]] += 1
            texts.update({k: int(v) for k, v in text_audit(row).items()})
        if counts != Counter(EXPECTED_COUNTS):
            raise ValueError("reference S2 source counts differ")
        reference = {"scope": "local reference metadata only; no remote files or audio decoded",
                     "rows": sum(counts.values()), "counts": dict(counts), "text_audit": dict(texts),
                     "sha256": sha256_file(args.reference_s2)}
        if args.reference_s3:
            compared = 0
            for s2, s3 in zip_longest(iter_rows(args.reference_s2), iter_rows(args.reference_s3)):
                if s2 is None or s3 is None or pairing_digest(s2) != pairing_digest(s3):
                    raise ValueError("reference S2/S3 identity/options/gold/normalized text mismatch")
                compared += 1
            reference["s3_pairing_rows_checked"] = compared
        report["reference_metadata"] = reference
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        previous = json.loads(args.report.read_text(encoding="utf-8"))
        report["previous_runs"] = previous.get("previous_runs", []) + [previous["latest"]]
    from mizar_s3_data_prepare.io_utils import write_json
    write_json(args.report, report)
    print(json.dumps(run, ensure_ascii=False))
    return int(run["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
