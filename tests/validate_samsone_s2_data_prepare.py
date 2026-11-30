"""Standard-library acceptance for stat-only S2 preparation; no audio decoding."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-s2", type=Path)
    parser.add_argument("--reference-s3", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "audit_reports/samsone_s2_data_prepare_validation.json")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "code/RSmol")]
    started = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromName("test_samsone_s2_data_prepare")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = [*(ROOT / "code/RSmol/samsone_s2_data_prepare").glob("*.py"),
             ROOT / "tests/test_samsone_s2_data_prepare.py", Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    subprocess.run([bash, "-n", str(ROOT / "code/RSmol/prepare_samsone_s2_data.sh")], check=True)
    readme = (ROOT / "code/RSmol/samsone_s2_data_prepare/README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```bash\n(.*?)```", readme, flags=re.S)
    for block in blocks:
        subprocess.run([bash, "-n"], input=block, text=True, check=True)
    sync_files = (ROOT / "code/RSmol/samsone_s2_data_prepare/sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [name for name in sync_files if not (ROOT / name).is_file()]
    if missing:
        raise ValueError(f"sync list missing files: {missing}")
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(sync_files) + "\n",
                             text=True, capture_output=True, cwd=ROOT)
    if ignored.returncode not in (0, 1) or ignored.stdout.strip():
        raise ValueError(f"sync list Git ignore check failed: {ignored.stdout} {ignored.stderr}")
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True)
    forbidden = sorted({name.split(".")[0] for name, module in sys.modules.items() if module is not None
                        and name.split(".")[0] in {"torch", "torchaudio", "soundfile", "numpy", "torchcodec", "transformers", "samsone_stage1"}})
    run = {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and not forbidden else "FAILED",
           "format": "samsone_s2_original_recording_paths_filtered_v2",
           "decode_status": "NOT_CHECKED", "audio_content_read_by_preparation": False,
           "tests_run": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic() - started,
           "failures": [{"test": str(t), "traceback": value} for t, value in result.errors + result.failures]}
    report = {"latest": run, "versions": {"python": sys.version},
              "runtime_dependencies": "Python standard library only", "forbidden_modules_imported": forbidden,
              "scope": "stat-only prepare/verify/reuse with source-audio reads forbidden; published cross-mount device/inode changes accepted, precise size/mtime changes rejected with diagnostics, same-process full-stat changes rejected; unchanged pairing/source rules, synthetic prior S3 metadata evidence, missing/empty files, invalid nonempty audio accepted; Bash conda/python interfaces explicitly simulated",
              "audio_decode_and_waveform_validation": "NOT_RUN_BY_DESIGN",
              "remote_production_s2_audio": "NOT_RUN_REMOTE_ONLY", "cuda": "NOT_RUN", "model_weights": "NOT_LOADED",
              "python310_syntax_files": len(files), "bash_syntax": "PASS",
              "delivery_checks": {"readme_bash_blocks": len(blocks), "readme_bash_syntax": "PASS",
                                  "sync_files": len(sync_files), "sync_missing": missing,
                                  "sync_git_ignored": [], "git_diff_whitespace": "PASS"}}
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
        # Keep the previous run's scope/environment together with its outcome;
        # historical decode-version PASS is not evidence for this stat-only run.
        report["previous_runs"] = previous.get("previous_runs", []) + [
            {k: v for k, v in previous.items() if k != "previous_runs"}]
    from mizar_s3_data_prepare.io_utils import write_json
    write_json(args.report, report)
    print(json.dumps(run, ensure_ascii=False))
    return int(run["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
