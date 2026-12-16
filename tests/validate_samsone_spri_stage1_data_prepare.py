"""Offline acceptance and optional full local-reference parser audit; no audio reads."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


def reference_check(path):
    from samsone_spri_stage1_data_prepare.io_utils import identity, iter_rows
    from samsone_spri_stage1_data_prepare.schema import Excluded, transform
    before = identity(path)
    counts, excluded, views, exceptions, orders = [Counter() for _ in range(5)]
    labels = {"before": Counter(), "after": Counter()}
    examples = defaultdict(list)
    start = time.monotonic()
    for index, raw in enumerate(iter_rows(path)):
        try:
            row = transform(raw, 1234)
            counts["retained"] += 1
            views[row["view"]] += 1
            orders[row["shuffle"]["policy"]] += 1
            if row["shuffle"]["applied"]:
                labels["before"][row["shuffle"]["original_gold_letter"]] += 1
                labels["after"][row["gold_letter"]] += 1
            if row["choices"][row["gold_option_index"]] != row["gold_choice"]:
                raise ValueError("gold content differs")
        except Excluded as error:
            counts["excluded"] += 1
            excluded[error.reason] += 1
        except Exception as error:
            counts["blocked"] += 1
            key = type(error).__name__ + ": " + str(error)
            exceptions[key] += 1
            if len(examples[key]) < 3:
                examples[key].append({"row_index": index, "original_metadata": raw})
        if (index + 1) % 200000 == 0:
            print("reference metadata parsed", index+1, dict(counts), flush=True)
    if identity(path) != before:
        raise ValueError("local reference metadata changed")
    return {"scope": "LOCAL_UNFILTERED_REFERENCE_SELECTION_ONLY_NOT_REMOTE_NOT_A_PUBLISHED_DATASET",
            "input": before, "rows": sum(counts.values()), "counts": dict(counts), "excluded": dict(excluded),
            "retained_views": dict(views), "order_policies": dict(orders),
            "reasonaqa_shuffled_gold_labels": {k: dict(v) for k, v in labels.items()},
            "errors": dict(exceptions), "error_examples": dict(examples), "seconds": time.monotonic()-start,
            "audio_content_read": False, "audio_stat": "NOT_RUN_REFERENCE_METADATA_ONLY",
            "tokenization": "NOT_RUN_REFERENCE_SELECTION_ONLY"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-manifest", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "code/RSmol")]
    start = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("test_samsone_spri_stage1_data_prepare"))
    package = ROOT / "code/RSmol/samsone_spri_stage1_data_prepare"
    for path in [*package.glob("*.py"), ROOT / "tests/test_samsone_spri_stage1_data_prepare.py", Path(__file__)]:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    subprocess.run([bash, "-n", str(ROOT / "code/RSmol/prepare_samsone_spri_stage1_data.sh")], check=True)
    blocks = re.findall(r"```bash\n(.*?)```", (package / "README.md").read_text(encoding="utf-8"), re.S)
    for block in blocks:
        subprocess.run([bash, "-n"], input=block, text=True, check=True)
    entries = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [p for p in entries if not (ROOT / p).is_file()]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(entries)+"\n", capture_output=True, text=True)
    if missing or ignored.returncode != 1 or ignored.stdout:
        raise ValueError(f"sync files missing/ignored: {missing}, {ignored.stdout}, {ignored.stderr}")
    forbidden = sorted(set(sys.modules) & {"torch", "transformers", "torchaudio", "numpy", "soundfile", "torchcodec", "librosa"})
    from samsone_spri_stage1_data_prepare.prepare import source_identity
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and not forbidden else "FAILED",
                         "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-start,
                         "failures": [{"test": str(t), "traceback": v} for t, v in result.failures+result.errors]},
              "scope": "synthetic real JSON/TSV, real complete official tokenizer, exact correct-choice permutations and exceptions, direct-only AudioMCQ, original metadata preserved, no audio open/import under guards, stat-only invalid-content fixture, original coverage, tamper/reseal rejection, lock/atomic publication/read-only reuse, no-ML real CLI, real Bash with explicit conda/python interfaces",
              "forbidden_modules": forbidden, "tested_source_identity": source_identity(),
              "production_remote_manifest": "NOT_RUN", "gpu": "NOT_RUN", "model_weights": "NOT_LOADED",
              "audio_content_read": False, "audio_decode": "NOT_RUN_BY_DESIGN",
              "delivery_checks": {"sync_files": len(entries), "readme_bash_blocks": len(blocks), "python310_syntax": "PASS", "bash_syntax": "PASS"},
              "development_notes": ["Initial sandbox test could not access freshly created Windows temporary directories; rerun outside sandbox. No production input was used."]}
    if args.reference_manifest:
        report["local_reference_parser"] = reference_check(args.reference_manifest)
        if report["local_reference_parser"]["counts"].get("blocked"):
            report["latest"]["status"] = "FAILED"
    path = ROOT / "audit_reports/samsone_spri_stage1_data_prepare_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["latest"]))
    return int(report["latest"]["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
