"""Offline CPU acceptance for filtering the existing sealed SPRI Stage 1 manifest."""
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
    from samsone_spri_stage1_data_prepare.prepare import source_identity as parent_identity
    from samsone_spri_stage1_manifest_filter.filter import source_identity
    parent_before = parent_identity()
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName("test_samsone_spri_stage1_manifest_filter"))
    package = ROOT / "code/RSmol/samsone_spri_stage1_manifest_filter"
    for path in [*package.glob("*.py"), ROOT / "tests/test_samsone_spri_stage1_manifest_filter.py", Path(__file__)]:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    subprocess.run([bash, "-n", str(ROOT / "code/RSmol/filter_samsone_spri_stage1_manifest.sh")], check=True)
    blocks = re.findall(r"```bash\n(.*?)```", (package / "README.md").read_text(encoding="utf-8"), re.S)
    for block in blocks:
        subprocess.run([bash, "-n"], input=block, text=True, check=True)
    entries = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [p for p in entries if not (ROOT / p).is_file()]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(entries)+"\n", capture_output=True, text=True)
    if missing or ignored.returncode != 1 or ignored.stdout:
        raise ValueError(f"sync files missing/ignored: {missing}, {ignored.stdout}, {ignored.stderr}")
    unchanged = parent_before == parent_identity()
    status = "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and unchanged else "FAILED"
    report = {"status": status, "tests": result.testsRun, "skipped": len(result.skipped),
              "seconds": round(time.monotonic()-started, 2),
              "failures": [{"test": str(t), "traceback": v} for t, v in result.failures+result.errors],
              "scope": "real sealed v2 fixture from unchanged original producer; exact retained bytes/order/offsets/maps; complete removal provenance; source-count guard; corrupt and resealed artifact rejection; original-audio open/stat forbidden; missing original inputs allowed; real CLI forbids tokenizer/ML imports",
              "parent_producer_unchanged": unchanged, "parent_source_identity": parent_before,
              "filter_source_identity": source_identity(),
              "delivery_checks": {"sync_files": len(entries), "readme_bash_blocks": len(blocks),
                                  "python310_syntax": "PASS", "bash_syntax": "PASS"},
              "production_remote_filter": "NOT_RUN", "audio_content_read_by_filter": False,
              "audio_stat_by_filter": "NOT_RUN", "audio_decode": "NOT_RUN", "gpu": "NOT_RUN"}
    output = ROOT / "audit_reports/samsone_spri_stage1_manifest_filter_validation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("status", "tests", "skipped", "seconds", "parent_producer_unchanged")}))
    return int(status != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
