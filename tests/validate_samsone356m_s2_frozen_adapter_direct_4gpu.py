"""Offline CPU acceptance; no production weights, remote jobs or CUDA."""
from __future__ import annotations
import argparse
import ast
import hashlib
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dependency-dir", type=Path, action="append", default=[])
    p.add_argument("--test", action="append", default=[])
    args = p.parse_args()
    git_env = dict(os.environ)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(x.resolve()) for x in args.dependency_dir] + [str(ROOT/"tests"), str(ROOT/"code/RSmol")]
    spec = importlib.util.spec_from_file_location("code", Path(sysconfig.get_path("stdlib"))/"code.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); sys.modules["code"] = mod
    original = importlib.util.find_spec
    with patch("importlib.util.find_spec", lambda name, *a, **kw: None if name == "torchaudio.lib._torchaudio" else original(name, *a, **kw)):
        import torchaudio  # Existing local CPU ABI adapter, test-only.
    import torch, transformers, soundfile
    started = time.monotonic()
    names = args.test or ["test_samsone356m_s2_frozen_adapter_direct_4gpu"]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu import contract
    from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.adapters import expected_parameters
    package = contract.PACKAGE
    files = [*package.glob("*.py"), ROOT/"tests/test_samsone356m_s2_frozen_adapter_direct_4gpu.py",
             ROOT/"tests/samsone356m_frozen_adapter_direct_4gpu_fixture.py", ROOT/"tests/samsone356m_frozen_adapter_direct_4gpu_cpu_worker.py", Path(__file__)]
    for file in files: ast.parse(file.read_text(encoding="utf-8"), feature_version=(3, 10))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    for file in (package/"run.sh", contract.ROOT/"run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh"):
        subprocess.run([bash, "-n", str(file)], check=True)
    parents = json.loads((package/"parent_sources.json").read_text())
    changed = [n for n, sha in parents["sources_lf_sha256"].items()
               if hashlib.sha256((ROOT/n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != sha]
    if changed: raise ValueError(f"protected sources changed: {changed}")
    rm_before = json.loads((package/"rm_before.json").read_text())
    rm_tail = (ROOT/"RM.md").read_bytes()[-rm_before["bytes"]:]
    if hashlib.sha256(rm_tail).hexdigest() != rm_before["sha256"]:
        raise ValueError("original RM bytes changed")
    blocks = re.findall(r"```bash\n(.*?)```", (package/"README.md").read_text(encoding="utf-8"), re.S)
    for block in blocks: subprocess.run([bash, "-n"], input=block, text=True, check=True)
    sync_files = (package/"sync_files.txt").read_text(encoding="utf-8").splitlines()
    report_path = ROOT/"audit_reports/samsone356m_s2_frozen_adapter_direct_4gpu_validation.json"
    missing = [n for n in sync_files if not (ROOT/n).is_file() and ROOT/n != report_path]
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(sync_files)+"\n",
        text=True, capture_output=True, cwd=ROOT, env=git_env)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f"sync files missing/ignored: {missing}; {ignored.stdout}; {ignored.stderr}")
    check_files = [*files, package/"README.md", package/"run.sh",
                   contract.ROOT/"run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh"]
    whitespace = [str(p) for p in check_files if any(line.rstrip() != line for line in p.read_text(encoding="utf-8").splitlines())]
    if whitespace: raise ValueError(f"trailing whitespace: {whitespace}")
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, env=git_env, check=True)
    import test_samsone356m_s2_frozen_adapter_direct_4gpu as tests
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped else "FAILED",
        "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-started,
        "selected_tests": names, "failures": [{"test": str(t), "traceback": v} for t, v in result.errors+result.failures]},
        "versions": {"python": sys.version, "torch": str(torch.__version__), "transformers": transformers.__version__,
                     "torchaudio": torchaudio.__version__, "soundfile": soundfile.__version__},
        "recipe": contract.RECIPE, "new_parameters": expected_parameters(),
        "new_parameters_total": sum(expected_parameters().values()), "original_trainable": 0,
        "resume_comparisons": tests.LAST_RESUME_COMPARISONS,
        "tested_code_identity": contract.code_identity(), "preservation": {"files": len(parents["sources_lf_sha256"]), "changed": changed},
        "delivery": {"sync_files": len(sync_files), "readme_bash_blocks": len(blocks),
                     "python310_syntax_files": len(files), "bash_scripts": 2, "original_rm_suffix": "PASS", "whitespace": "PASS"},
        "scope": "Real small four-block Whisper encoder and native32 Llama in CPU FP32; synthetic mel features and S2 fixtures. Production dimensions use meta inventory. Four real CPU Gloo ranks execute production4/micro2/GA8/GBS64 including empty-rank tail and two resume positions; all audio reads shared_direct with no copying. Shell vc/conda/CUDA interfaces are fixtures. No remote production checkpoint/CUDA/NCCL/3090/remote submission.",
        "production_checkpoint": "REMOTE_ONLY_NOT_RUN", "cuda": "NOT_RUN", "remote_submission": "NOT_RUN"}
    path = ROOT/"audit_reports/samsone356m_s2_frozen_adapter_direct_4gpu_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["latest"]), flush=True)
    return int(report["latest"]["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
