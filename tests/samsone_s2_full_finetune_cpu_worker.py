"""Explicit CPU fixture: real native 30-layer LM/DDP/trainer; tiny audio encoder."""
import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("code", Path(sysconfig.get_path("stdlib")) / "code.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.modules["code"] = module
original = importlib.util.find_spec
with patch("importlib.util.find_spec", lambda name, *a, **kw: None if name == "torchaudio.lib._torchaudio" else original(name, *a, **kw)):
    import torchaudio  # Test-only existing local CPU ABI adapter; production has no adapter.
import json
import torch
import torch.distributed as dist
from test_samsone_s2_full_finetune import tiny_bundle
from samsone_s2_full_finetune.train import execute

if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        bundle = tiny_bundle(config["text_model_dir"])
        execute(config, torch.device("cpu"), model_bundle=bundle,
                stop_after=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    finally:
        dist.destroy_process_group()
