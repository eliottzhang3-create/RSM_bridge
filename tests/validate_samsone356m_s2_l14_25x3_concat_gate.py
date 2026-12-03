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
    for name in ("test_samsone356m_s2_l14_25x3_concat_gate", "test_samsone356m_s2_l14_25x3_adaptation",
                 "test_samsone356m_s2_l14_25x3_recurrence", "test_samsone356m_s2_full_finetune",
                 "test_samsone356m_s2_adaptation", "test_samsone_stage1", "test_samsone356m_eval"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    package = ROOT / "code/RSmol/samsone356m_s2_l14_25x3_concat_gate"
    files = [*package.glob("*.py"), ROOT / "tests/test_samsone356m_s2_l14_25x3_concat_gate.py",
             ROOT / "tests/samsone356m_s2_l14_25x3_concat_gate_cpu_worker.py",
             ROOT / "tests/test_samsone356m_s2_l14_25x3_adaptation.py",
             ROOT / "tests/test_samsone356m_s2_l14_25x3_recurrence.py", ROOT / "tests/samsone356m_s2_training_fixture.py", Path(__file__)]
    for file in files:
        ast.parse(file.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    for file in (ROOT / "code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh", package / "run.sh"):
        subprocess.run([bash, "-n", str(file)], check=True)
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped else "FAILED",
        "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-started,
        "failures": [{"test": str(t), "traceback": value} for t, value in result.errors + result.failures]},
        "versions": {"python": sys.version, "torch": str(torch.__version__), "transformers": transformers.__version__,
                     "torchaudio": torchaudio.__version__, "soundfile": soundfile.__version__},
        "scope": "Real FP32 small32 native LM/projector/loss, L14-25 three-pass56 calls/gates25,37,49/final norm once, eager/SDPA independent recurrence and full shared-gradient sum versus three independently parameterized uses;39 retained output gradients; original Parameter/tied objects and all32/projector/norm/gate task gradients; real960-width15:5 two-layer GQA/projector/three-gate backward and full32x960 meta inventory317771520 trainable. Official360M tokenizer/BPE and sealedS2 original recordings/stat-only/merged rejection; both LR curves at all12789 positions and unique optimizer membership; full checkpoint corruption/route/group/gate/frozen rejection. Production recipe8 ranks/micro2/GA4/GBS64; four real CPU Gloo processes execute production trainer with explicit4-rank/micro2/GA8/GBS64 test-only geometry for three epochs and empty-rank tail, uninterrupted versus intra-epoch/epoch-boundary resume model and AdamW moments within strict FP32 tolerances with measured bitwise flags/max deltas; frozen values/counters exact. Unmodified356M training/evaluation and stage1 regression included. Tiny audio encoder/features, synthetic datasets and vc/conda/CUDA interfaces explicit fixtures; stage1 also covers real SoundFile/resampling/Whisper. No production checkpoint/CUDA/NCCL/3090/remote submission.",
        "test_only_audio_extension_adapter": True, "python310_syntax_files": len(files), "bash_scripts": 2,
        "production_checkpoint": "REMOTE_ONLY_NOT_RUN", "cuda": "NOT_RUN", "remote_submission": "NOT_RUN"}
    from samsone356m_s2_l14_25x3_concat_gate.contract import RECIPE, code_identity
    report.update(recipe=RECIPE, tested_code_identity=code_identity())
    import hashlib
    parents=json.loads((package/"parent_sources.json").read_text(encoding="utf-8"))
    changed=[name for name,sha in parents["sources_lf_sha256"].items()
             if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=sha]
    preservation={"status":"PASS" if not changed else "FAILED", "protected_files":len(parents["sources_lf_sha256"]),
                  "changed":changed, "tested_code_identity":code_identity()}
    write_path=ROOT/"audit_reports/samsone356m_s2_l14_25x3_concat_gate_preservation.json"
    write_path.write_bytes((json.dumps(preservation,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
    report["preservation"]=preservation
    if changed: raise ValueError(f"protected sources changed: {changed}")

    if args.reference_s2:
        from mizar_s3_data_prepare.io_utils import iter_rows, sha256_file
        from samsone356m_s2_l14_25x3_concat_gate.data import encode_record, text_dataset
        from samsone356m_s2_l14_25x3_concat_gate.data import native_tokenizer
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
    path = ROOT / "audit_reports/samsone356m_s2_l14_25x3_concat_gate_validation.json"
    sync_files = (package / "sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing = [name for name in sync_files if not (ROOT / name).is_file() and ROOT / name != path]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(sync_files)+"\n",
                             text=True, capture_output=True, cwd=ROOT, env=git_env)
    if missing or ignored.returncode not in (0, 1) or ignored.stdout.strip():
        raise ValueError(f"sync list missing/ignored: {missing}, {ignored.stdout}, {ignored.stderr}")
    whitespace = [str(p) for p in [*files, package / "README.md", package / "run.sh",
                   ROOT / "code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh"]
                  if any(line.rstrip() != line for line in p.read_text(encoding="utf-8").splitlines())]
    if whitespace:
        raise ValueError(f"trailing whitespace: {whitespace}")
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True, env=git_env)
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
