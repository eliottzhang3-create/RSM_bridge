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
    parser.add_argument("--resource-update", action="store_true",
                        help="Run the five affected four-GPU launch, geometry and full-state resume checks")
    args = parser.parse_args()
    # Existing regression fixtures patch os.environ. On Windows, restoring it
    # drops empty Git-injected values from the process environment. Preserve the
    # original explicit mapping for all Git delivery checks.
    git_env = dict(os.environ)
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
    names = ("test_samsone356m_s2_full_finetune", "test_samsone356m_s2_adaptation", "test_samsone_stage1", "test_samsone356m_eval")
    if args.resource_update:
        names = tuple("test_samsone356m_s2_full_finetune.TrainingTests." + name for name in (
            "test_lr_endpoints_three_epochs_and_exact_production_shards",
            "test_main_keeps_admission_error_when_failure_report_write_also_fails",
            "test_real_bash_preview_single_submission_and_preflight_failure",
            "test_gpu_bash_failure_always_invokes_owned_cleanup",
            "test_four_real_gloo_ranks_full_production_loop_resume_exact"))
    for name in names:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    package = ROOT / "code/RSmol/samsone356m_s2_full_finetune"
    files = [*package.glob("*.py"), ROOT / "tests/test_samsone356m_s2_full_finetune.py",
             ROOT / "tests/samsone356m_s2_full_finetune_cpu_worker.py",
             ROOT / "tests/test_samsone356m_s2_adaptation.py", ROOT / "tests/samsone356m_s2_training_fixture.py", Path(__file__)]
    for file in files:
        ast.parse(file.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    for file in (ROOT / "code/RSmol/run_samsone356m_s2_full_finetune_3090.sh", package / "run.sh"):
        subprocess.run([bash, "-n", str(file)], check=True)
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped else "FAILED",
        "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-started,
        "failures": [{"test": str(t), "traceback": value} for t, value in result.errors + result.failures]},
        "versions": {"python": sys.version, "torch": str(torch.__version__), "transformers": transformers.__version__,
                     "torchaudio": torchaudio.__version__, "soundfile": soundfile.__version__},
        "scope": "native FP32 width16 32-layer Llama/projector/loss/all32+final-norm gradients, official full360M tokenizer/config/BPE, production32x960 meta inventory and real width960 15:5 two-layer backward; sealed S2 StrongAC-direct/AVQA original recording maps, stat-only indexing, merged format rejection, exact no-padding sampling; four real CPU Gloo ranks run the production trainer for three epochs with micro2/GA8 and an empty-rank tail, then compare uninterrupted versus within-epoch and epoch-boundary continuation with FP32 rtol1e-5/atol1e-8 after separately verifying bitwise model/AdamW and exact Python/NumPy/CPU RNG restoration; cross-node device/inode differences at admission/final verification, portable raw-copy stat and same-node replacement rejection; early failure and diagnostic-I/O-error preservation. Tiny audio encoder/features and CLI failure injection are explicit fixtures; Bash vc/conda/python interfaces are fixtures. Unchanged stage1 and356M evaluation regressions included; stage1 executes real SoundFile/resampling/Whisper frontend. Production4-rank GBS64 shard/LR/horizon math checked, not GPU numerical execution.",
        "test_only_audio_extension_adapter": True, "python310_syntax_files": len(files), "bash_scripts": 2,
        "production_checkpoint": "REMOTE_ONLY_NOT_RUN", "cuda": "NOT_RUN", "remote_submission": "NOT_RUN"}
    report["selection"] = "four_gpu_resource_update" if args.resource_update else "full_suite"
    report["scope"] = (
        "Four real CPU Gloo ranks execute the production trainer with the production4xmicro2xGA8=GBS64 geometry, "
        "native32-layer FP32 LM/projector and65 synthetic sealed S2 rows for three epochs; one-row tails have three empty ranks. "
        "Every rank checks model/AdamW restoration bitwise before DDP and exact Python/NumPy/CPU RNG restoration. "
        "Uninterrupted, within-epoch and epoch-boundary continuation model/AdamW values compared with FP32 rtol1e-5/atol1e-8; four per-rank final CPU RNG states equal. "
        "Full64 and tail56/one-row shard coverage, unchanged12789-update horizon/LR endpoints; production guard rejects8-rank/old geometry. "
        "Real Bash launch preview/single submission/CPU failure zero submission/torchrun4/owned cleanup; vc/conda/python interfaces are fixtures. "
        "Tiny audio encoder/features are explicit fixtures; production checkpoint/CUDA/NCCL/3090 training not run. "
        "Original59-test8-GPU full-suite results retained in previous_runs; unchanged numerical routines not retested by this focused run."
        if args.resource_update else report["scope"])
    from samsone356m_s2_full_finetune.contract import RECIPE, code_identity
    report.update(recipe=RECIPE, tested_code_identity=code_identity())
    if args.reference_s2:
        from mizar_s3_data_prepare.io_utils import iter_rows, sha256_file
        from samsone356m_s2_full_finetune.data import encode_record, text_dataset
        from samsone356m_s2_full_finetune.data import native_tokenizer
        tokenizer = native_tokenizer(package / "assets/smollm2-360m")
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
    path = ROOT / "audit_reports/samsone356m_s2_full_finetune_validation.json"
    sync_files = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [name for name in sync_files if not (ROOT / name).is_file() and ROOT / name != path]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(sync_files)+"\n",
                             text=True, capture_output=True, cwd=ROOT, env=git_env)
    if missing or ignored.returncode not in (0, 1) or ignored.stdout.strip():
        raise ValueError(f"sync list missing/ignored: {missing}, {ignored.stdout}, {ignored.stderr}")
    whitespace = [str(p) for p in [*files, package / "README.md", package / "run.sh",
                   ROOT / "code/RSmol/run_samsone356m_s2_full_finetune_3090.sh"]
                  if any(line.rstrip() != line for line in p.read_text(encoding="utf-8").splitlines())]
    if whitespace:
        raise ValueError(f"trailing whitespace: {whitespace}")
    subprocess.run(["git", "diff", "--check", "--", str(package),
                    "code/RSmol/run_samsone356m_s2_full_finetune_3090.sh",
                    *[str(p) for p in files], "RM.md",
                    "audit_reports/samsone356m_s2_full_finetune_validation.json",
                    "audit_reports/samsone356m_s2_full_finetune_4gpu_update.json"],
                   cwd=ROOT, check=True, env=git_env)
    report["delivery_checks"] = {"sync_files": len(sync_files), "sync_missing": missing,
                                 "sync_ignored": [], "whitespace": "PASS"}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(report["latest"]))
    return int(report["latest"]["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
