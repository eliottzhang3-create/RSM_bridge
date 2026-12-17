"""Offline native CPU acceptance; production checkpoint/CUDA stay remote."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--dependency-dir", type=Path, action="append", default=[])
    parser.add_argument("--test", action="append", default=[])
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
    from samsone356m_speech_stage2_l14_28x2_token_gate import contract
    protected = json.loads((contract.PACKAGE / "parent_sources.json").read_text())["protected_sha256"]
    def protected_ok():
        return all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha for p, sha in protected.items())
    if not protected_ok():
        raise ValueError("protected parent/prepared-data producer changed before validation")
    started = time.monotonic()
    starting_code = contract.code_identity()
    names = args.test or ["test_samsone356m_speech_stage2_l14_28x2_token_gate"]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = [*contract.PACKAGE.glob("*.py"), ROOT / "tests/test_samsone356m_speech_stage2_l14_28x2_token_gate.py",
             ROOT / "tests/samsone356m_speech_stage2_l14_28x2_token_gate_cpu_worker.py", Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    for script in (contract.PACKAGE / "run.sh", ROOT / "code/RSmol/run_samsone356m_speech_stage2_l14_28x2_token_gate_3090.sh"):
        subprocess.run([bash, "-n", str(script)], check=True)
    passed = result.wasSuccessful() and not result.skipped and protected_ok() and contract.code_identity() == starting_code
    report = {"status": "PASS_LOCAL_CPU" if passed else "FAILED", "tests": result.testsRun,
              "skipped": len(result.skipped), "elapsed_seconds": round(time.monotonic() - started, 3),
              "failures": [{"test": str(t), "traceback": value} for t, value in result.errors + result.failures],
              "selection": names, "protected_existing_files": len(protected), "protected_existing_files_unchanged": protected_ok(),
              "tested_code_identity": contract.code_identity(), "recipe": contract.RECIPE,
              "code_stable_during_validation": contract.code_identity() == starting_code,
              "versions": {"python": sys.version, "torch": str(torch.__version__), "transformers": transformers.__version__,
                           "torchaudio": torchaudio.__version__, "soundfile": soundfile.__version__},
              "python310_syntax_files": len(files), "bash_scripts": 2,
              "scope": "Real AURAL export/text-view/index preserving complete saved CoT/answer IDs with fixed prompt, actual FLAC decode/resampling/Whisper features, exact Stage1 model-only transfer before installing recurrence and frozen/tied inventory. Native32 width16 Llama executes shared L14-28 twice (47 calls) with one candidate-only Linear(hidden,1)/sigmoid gate after both passes; independent forward and full-gradient references, production-width961 gate inventory, causality and explicit full-prefix no-cache greedy. Three named LR curves and schema204 full-state resume; baseline203/Stage1202 and incorrect gate LR rejected. Two Gloo ranks run three epochs GA8+clip+staging+prefetch with a single-real-row tail and within/boundary full-state restore, learned gate and moments retained, valid-token gate statistics exclude padding and dummy ranks. Production weights and8GPU/CUDA not run.",
              "production_checkpoint": "REMOTE_ONLY_NOT_LOADED", "cuda_nccl_8gpu": "NOT_RUN", "remote_submission": "NOT_RUN"}
    path = ROOT / "audit_reports/samsone356m_speech_stage2_l14_28x2_token_gate_validation.json"
    if path.exists():
        old = json.loads(path.read_text())
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("status", "tests", "skipped", "elapsed_seconds", "protected_existing_files_unchanged")}))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
