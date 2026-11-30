"""Offline cross-range validation; no production weights or GPU submission."""
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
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
    sys.path[:0] = [str(p.resolve()) for p in args.dependency_dir] + [str(ROOT / "tests"), str(ROOT / "code/RSmol")]
    spec = importlib.util.spec_from_file_location("code", Path(sysconfig.get_path("stdlib")) / "code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["code"] = module
    original = importlib.util.find_spec
    with patch("importlib.util.find_spec", lambda name, *a, **kw: None if name == "torchaudio.lib._torchaudio" else original(name, *a, **kw)):
        import torchaudio
    import torch
    torch.set_num_threads(1)
    started = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromName("test_samsone_s2_retargeted_ranges")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"latest": {"status": "PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped else "FAILED",
        "tests": result.testsRun, "skipped": len(result.skipped), "seconds": time.monotonic()-started,
        "failures": [{"test": str(t), "traceback": value} for t, value in result.errors + result.failures]},
        "scope": "three real width16 native AudioLM/projector/30-physical/38-logical models with full34111 vocabulary and explicit tiny audio encoder/features; initial tensor values exactly equal; actual layer membership of high-LR optimizer groups differs only by scope; each model executes one real AdamW task update and creates its full checkpoint; all six cross-route restores and six forged route/contract restores reject; all thirteen production files per retargeted route match parent after reversing only scope/naming edits",
        "test_only_audio_extension_adapter": True, "production_weights": "NOT_READ", "cuda": "NOT_RUN",
        "remote_submission": "NOT_RUN", "torch": str(torch.__version__)}
    for name in ("test_samsone_s2_retargeted_ranges.py", "validate_samsone_s2_retargeted_ranges.py"):
        ast.parse((ROOT / "tests" / name).read_text(encoding="utf-8"), feature_version=(3, 10))
    path = ROOT / "audit_reports/samsone_s2_retargeted_ranges_validation.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        report["previous_runs"] = old.get("previous_runs", []) + [{k: v for k, v in old.items() if k != "previous_runs"}]
    path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))
    print(json.dumps(report["latest"]))
    return int(report["latest"]["status"] != "PASS_LOCAL_CPU")


if __name__ == "__main__":
    raise SystemExit(main())
