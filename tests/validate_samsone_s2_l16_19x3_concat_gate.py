"""Offline CPU acceptance; production checkpoint/CUDA/3090 training not run."""
from __future__ import annotations
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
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
    parser.add_argument("--reference-s2", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(p.resolve()) for p in args.dependency_dir] + [str(ROOT / "tests"), str(ROOT / "code/RSmol")]
    spec = importlib.util.spec_from_file_location("code", Path(sysconfig.get_path("stdlib")) / "code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["code"] = module
    original = importlib.util.find_spec
    with patch("importlib.util.find_spec", lambda name, *a, **kw: None if name == "torchaudio.lib._torchaudio" else original(name, *a, **kw)):
        import torchaudio
    import torch, transformers, soundfile
    started = time.monotonic()
    suite = unittest.TestSuite()
    for name in ("test_samsone_s2_l16_19x3_concat_gate", "test_samsone_s2_l16_19x3_concat_gate_recurrence",
                 "test_samsone_s2_full_finetune", "test_samsone_stage1"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    package = ROOT / "code/RSmol/samsone_s2_l16_19x3_concat_gate"
    files = [*package.glob("*.py"), ROOT / "tests/test_samsone_s2_l16_19x3_concat_gate.py",
             ROOT / "tests/test_samsone_s2_l16_19x3_concat_gate_recurrence.py",
             ROOT / "tests/samsone_s2_l16_19x3_concat_gate_cpu_worker.py", Path(__file__)]
    for file in files:
        ast.parse(file.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    for file in (ROOT / "code/RSmol/run_samsone_s2_l16_19x3_concat_gate_3090.sh", package / "run.sh"):
        subprocess.run([bash, "-n", str(file)], check=True)
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped else "FAILED",
        "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-started,
        "failures": [{"test": str(t), "traceback": value} for t, value in result.errors + result.failures]},
        "versions": {"python": sys.version, "torch": str(torch.__version__), "transformers": transformers.__version__,
                     "torchaudio": torchaudio.__version__, "soundfile": soundfile.__version__},
        "scope": "isolated FP32 L16-19 x3 only; explicit zero-based15..18 schedule/LR membership with exact named optimizer group membership; native mask/RoPE,30 physical/38 calls,shared concat channel gate all three passes,width576 short decoder fixture,eager/SDPA independent oracle,15 retained output gradients,native AudioLM/projector/loss/full tokenizer and real SoundFile; complete production LR positions;2-rank real CPU Gloo trainer/two epochs/tail empty rank/interrupt/resume with final models and AdamW moments bitwise equal; parent L11-14 checkpoint rejected despite same tensor inventory; original full-finetune16 and stage1 21 unchanged regressions. Tiny encoder/features and Bash vc/conda are explicit fixtures; production assets/CUDA not tested",
        "test_only_audio_extension_adapter": True, "python310_syntax_files": len(files), "bash_scripts": 2,
        "production_checkpoint": "REMOTE_ONLY_NOT_RUN", "cuda": "NOT_RUN", "remote_submission": "NOT_RUN"}
    from samsone_s2_l16_19x3_concat_gate.contract import RECIPE, code_identity
    report.update(recipe=RECIPE, tested_code_identity=code_identity())
    if args.reference_s2:
        from mizar_s3_data_prepare.io_utils import iter_rows, sha256_file
        from samsone_s2_l16_19x3_concat_gate.data import encode_record, text_dataset
        from test_samsone_stage1 import TensorTests
        TensorTests.setUpClass()
        tokenizer = TensorTests().upstream_tokenizer()
        dataset = text_dataset(tokenizer)
        count, longest = 0, 0
        for row in iter_rows(args.reference_s2):
            encoded = encode_record(row, dataset)
            longest = max(longest, 52 + len(encoded["post"]))
            count += 1
        report["reference_s2"] = {"rows": count, "max_native_sequence_tokens": longest,
            "sha256": sha256_file(args.reference_s2), "scope": "local original metadata; production retained rows not inspected locally"}
    readme = package / "README.md"
    if readme.exists():
        blocks = re.findall(r"```bash\n(.*?)```", readme.read_text(encoding="utf-8"), re.S)
        for block in blocks: subprocess.run([bash, "-n"], input=block, text=True, check=True)
        report["readme_bash_blocks"] = len(blocks)
    sync_files = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [name for name in sync_files if not (ROOT / name).is_file()]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(sync_files)+"\n",
                             text=True, capture_output=True, cwd=ROOT)
    if missing or ignored.returncode not in (0, 1) or ignored.stdout.strip():
        raise ValueError(f"sync list missing/ignored: {missing}, {ignored.stdout}, {ignored.stderr}")
    whitespace = [str(p) for p in [*files, package / "README.md", package / "run.sh",
                   ROOT / "code/RSmol/run_samsone_s2_l16_19x3_concat_gate_3090.sh"]
                  if any(line.rstrip() != line for line in p.read_text(encoding="utf-8").splitlines())]
    if whitespace:
        raise ValueError(f"trailing whitespace: {whitespace}")
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True)
    report["delivery_checks"] = {"sync_files": len(sync_files), "sync_missing": missing,
                                 "sync_ignored": [], "whitespace": "PASS"}
    path = ROOT / "audit_reports/samsone_s2_l16_19x3_concat_gate_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(report["latest"]))
    return int(report["latest"]["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
