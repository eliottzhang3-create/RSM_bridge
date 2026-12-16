"""Offline acceptance for metadata-only full-view SPRI manifest merging."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


def protected_identity():
    packages = ("samsone_spri_stage1", "samsone_spri_stage1_data_prepare", "samsone_spri_stage1_manifest_filter")
    paths = [p for name in packages for p in (ROOT / "code/RSmol" / name).glob("*") if p.is_file()]
    paths += [ROOT / "code/RSmol" / name for name in ("run_samsone_spri_stage1_3090.sh", "prepare_samsone_spri_stage1_data.sh", "filter_samsone_spri_stage1_manifest.sh")]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "code/RSmol")]
    from samsone_spri_stage1_manifest_merge.merge import source_identity
    before, code = protected_identity(), source_identity()
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("test_samsone_spri_stage1_manifest_merge"))
    package = ROOT / "code/RSmol/samsone_spri_stage1_manifest_merge"
    for path in [*package.glob("*.py"), Path(__file__), ROOT / "tests/test_samsone_spri_stage1_manifest_merge.py"]:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    subprocess.run([bash, "-n", str(ROOT / "code/RSmol/merge_samsone_spri_stage1_manifest.sh")], check=True)
    blocks = re.findall(r"```bash\n(.*?)```", (package / "README.md").read_text(encoding="utf-8"), re.S)
    for block in blocks:
        subprocess.run([bash, "-n"], input=block, text=True, check=True)
    entries = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [p for p in entries if not (ROOT / p).is_file()]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(entries) + "\n", capture_output=True, text=True)
    if missing or ignored.returncode != 1 or ignored.stdout:
        raise ValueError((missing, ignored.stdout, ignored.stderr))
    unchanged, stable = before == protected_identity(), code == source_identity()
    status = "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and unchanged and stable else "FAILED"
    report = {"status": status, "tests": result.testsRun, "skipped": len(result.skipped), "seconds": round(time.monotonic()-started, 2),
              "failures": [{"test": str(t), "traceback": v} for t, v in result.errors + result.failures],
              "protected_existing_files": len(before), "protected_existing_files_unchanged": unchanged,
              "source_stable": stable, "tested_source_identity": code,
              "scope": "sealed synthetic v2/v3 with actual original producer; exact original-row coverage, unchanged choice permutations/gold, full original CoT/open/caption and very long text retained; no audio open/stat or tokenizer/ML imports in merge; missing-size metadata allowed; corrupt/resealed duplicates and reports rejected; real CLI",
              "delivery_checks": {"sync_paths": len(entries), "readme_bash_blocks": len(blocks), "python310_syntax": "PASS", "bash_syntax": "PASS"},
              "production_remote_merge": "NOT_RUN", "audio_content_read_by_merge": False, "audio_stat_by_merge": False,
              "audio_length_audit": "NOT_RUN_BY_REQUEST", "tokenization_by_merge": "NOT_RUN_BY_REQUEST", "gpu": "NOT_RUN"}
    output = ROOT / "audit_reports/samsone_spri_stage1_manifest_merge_validation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("status", "tests", "skipped", "seconds", "protected_existing_files_unchanged")}))
    return int(status != "PASS_LOCAL_CPU")


if __name__ == "__main__": raise SystemExit(main())
