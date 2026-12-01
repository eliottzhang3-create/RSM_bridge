"""Offline CPU acceptance for isolated LoopRes. No production assets/CUDA/jobs."""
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
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(p.resolve()) for p in args.dependency_dir] + [str(ROOT/"tests"), str(ROOT/"code/RSmol")]
    spec = importlib.util.spec_from_file_location("code", Path(sysconfig.get_path("stdlib"))/"code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["code"] = module
    original = importlib.util.find_spec
    with patch("importlib.util.find_spec", lambda name, *a, **kw:
               None if name == "torchaudio.lib._torchaudio" else original(name, *a, **kw)):
        import torchaudio
    import torch, transformers, soundfile
    started = time.monotonic()
    suite, counts = unittest.TestSuite(), {}
    for name in ("test_samsone_s2_l11_22x3_loopres", "test_samsone_s2_l11_22x3_loopres_recurrence",
                 "test_samsone_s2_l11_22x3_loopres_training_data", "test_samsone_stage1",
                 "test_samsone_s2_l11_22x3_concat_gate"):
        tests = unittest.defaultTestLoader.loadTestsFromName(name)
        counts[name] = tests.countTestCases()
        suite.addTests(tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    from samsone_s2_l11_22x3_loopres.contract import RECIPE, PACKAGE, code_identity
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped else "FAILED",
        "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-started,
        "failures": [{"test": str(t), "traceback": v} for t,v in result.errors+result.failures]},
        "versions": {"python": sys.version, "torch": str(torch.__version__), "transformers": transformers.__version__,
                     "torchaudio": torchaudio.__version__, "soundfile": soundfile.__version__},
        "suite_counts": counts, "recipe": RECIPE, "tested_code_identity": code_identity(),
        "scope": "native tiny 30-layer Llama/AudioLM/projector, full official tokenizer and real SoundFile/resampling; independent official CPU read and FP64 every-input gradient; eager/SDPA complete independent recurrence, 54 layer calls/73 reads/all source identities/109 intermediate gradients; width576 GQA9:3 short forward; zero-query gradients and later key learning; all single-LR production cursors, WD0.01 including vectors; valid updated full checkpoints in both routes and corruption/cross-route rejection; real two-process CPU Gloo production trainer, exact two epochs/tail/empty rank and bitwise interrupt/resume model and AdamW moments; merged S1/S2/direct/CoT sealed data contracts; original stage1 and unchanged parent trainer regressions",
        "fixtures": "tiny audio encoder/features in training; Bash vc/conda/python interfaces mocked; CPU Gloo uses explicit mount-local stat fixture; no real vc command or production assets",
        "test_only_audio_extension_adapter": True, "production_checkpoint": "REMOTE_ONLY_NOT_RUN",
        "cuda": "NOT_RUN", "nccl_3090_memory_throughput_convergence": "NOT_RUN", "remote_submission": "NOT_RUN"}
    errors = []
    try:
        files = [*PACKAGE.rglob("*.py"), *[ROOT/"tests"/n for n in (
            "test_samsone_s2_l11_22x3_loopres.py", "test_samsone_s2_l11_22x3_loopres_recurrence.py",
            "test_samsone_s2_l11_22x3_loopres_training_data.py", "samsone_s2_l11_22x3_loopres_cpu_worker.py")], Path(__file__)]
        for file in files: ast.parse(file.read_text(encoding="utf-8"), feature_version=(3,10))
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        for file in (ROOT/"code/RSmol/run_samsone_s2_l11_22x3_loopres_3090.sh", PACKAGE/"run.sh"):
            subprocess.run([bash,"-n",str(file)], check=True)
        blocks = re.findall(r"```bash\n(.*?)```", (PACKAGE/"README.md").read_text(encoding="utf-8"), re.S)
        for block in blocks: subprocess.run([bash,"-n"], input=block, text=True, check=True)
        sync = (PACKAGE/"sync_files.txt").read_text(encoding="utf-8").splitlines()
        missing = [n for n in sync if not (ROOT/n).is_file()]
        ignored = subprocess.run(["git","check-ignore","--stdin"], input="\n".join(sync)+"\n",
                                 text=True,capture_output=True,cwd=ROOT)
        if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
            raise ValueError(f"sync missing/ignored: {missing}, {ignored.stdout}, {ignored.stderr}")
        whitespace = [str(p) for p in files+[PACKAGE/"README.md", PACKAGE/"run.sh",
                       ROOT/"code/RSmol/run_samsone_s2_l11_22x3_loopres_3090.sh"]
                      if any(line.rstrip()!=line for line in p.read_text(encoding="utf-8").splitlines())]
        if whitespace: raise ValueError(f"trailing whitespace: {whitespace}")
        subprocess.run(["git","diff","--check"],cwd=ROOT,check=True)
        report["delivery_checks"] = {"python310_syntax_files": len(files), "bash_scripts": 2,
            "readme_bash_blocks": len(blocks), "sync_files": len(sync), "sync_missing": missing,
            "sync_ignored": [], "whitespace": "PASS"}
    except Exception:
        import traceback
        errors.append(traceback.format_exc())
        report["latest"]["status"] = "FAILED"
    report["delivery_errors"] = errors
    path = ROOT/"audit_reports/samsone_s2_l11_22x3_loopres_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = [v for v in old.get("previous_runs",[]) if v] + [
            {k:v for k,v in old.items() if k!="previous_runs"}]
    path.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
    print(json.dumps(report["latest"]))
    for error in errors: print(error,file=sys.stderr)
    return int(report["latest"]["status"]!="PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
