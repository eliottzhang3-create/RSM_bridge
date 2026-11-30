"""Offline CPU acceptance for mixed AudioMCQ/S2 preparation; no production assets."""
from __future__ import annotations

import ast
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
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "code/RSmol")]
    start = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromName("test_samsone_ac_avqa_data_prepare")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    package = ROOT / "code/RSmol/samsone_ac_avqa_data_prepare"
    files = [*package.glob("*.py"), ROOT / "tests/test_samsone_ac_avqa_data_prepare.py", Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    subprocess.run([bash, "-n", str(ROOT / "code/RSmol/prepare_samsone_ac_avqa_data.sh")], check=True)
    blocks = re.findall(r"```bash\n(.*?)```", (package / "README.md").read_text(encoding="utf-8"), re.S)
    for block in blocks:
        subprocess.run([bash, "-n"], input=block, text=True, check=True)
    entries = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [p for p in entries if not (ROOT / p).is_file()]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(entries)+"\n", text=True, capture_output=True)
    if missing or ignored.returncode != 1 or ignored.stdout:
        raise ValueError(f"sync missing/ignored: {missing}, {ignored.stdout}, {ignored.stderr}")
    forbidden = sorted({n.split(".")[0] for n in sys.modules} & {"torch", "transformers", "torchaudio", "soundfile", "numpy"})
    subprocess.run(["git", "diff", "--check"], check=True)
    from samsone_ac_avqa_data_prepare.prepare import source_identity
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and not forbidden else "FAILED",
                          "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-start,
                          "failures": [{"test": str(t), "traceback": v} for t, v in result.failures+result.errors]},
              "scope": "real synthetic sealed S2 plus all S1 strong/weak/direct/CoT views, exact duplicate provenance, full original metadata preserved, independent native HF QATextDataset parity with official full vocabulary in a separate process, path stat without audio content reads, conflicts/missing/overlength/EOS/count failures block publication, atomic publish/lock/readonly reuse, tamper/resealed wrong map rejected, actual verify/check-args CLI without ML imports; real Bash uses explicit conda/python fixtures",
              "forbidden_modules_in_preparation_test_process": forbidden, "python": sys.version,
              "production_assets": "REMOTE_ONLY_NOT_RUN", "audio_decode": "NOT_CHECKED_BY_DESIGN",
              "model_weights": "NOT_LOADED", "gpu_submission": "NOT_RUN", "python310_syntax_files": len(files),
              "tested_source_identity": source_identity(),
              "delivery_checks": {"bash_scripts": 1, "readme_bash_blocks": len(blocks), "sync_files": len(entries),
                                  "sync_missing": missing, "sync_ignored": [], "whitespace": "PASS"}}
    path = ROOT / "audit_reports/samsone_ac_avqa_data_prepare_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))
    print(json.dumps(report["latest"]))
    return int(report["latest"]["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
