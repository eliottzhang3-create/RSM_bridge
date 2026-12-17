"""Explicit two-CPU-rank test of the production speech trainer/resume path."""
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
    import torchaudio  # Existing local CPU ABI adapter only; not production.
import json
import torch
import torch.distributed as dist
from test_samsone356m_speech_stage2_l14_28x2_token_gate import tiny_bundle
from samsone356m_speech_stage2_l14_28x2_token_gate import train, checkpoint


def equal_tree(expected, actual):
    if torch.is_tensor(expected):
        assert torch.equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            equal_tree(expected[key], actual[key])
    elif isinstance(expected, (tuple, list)):
        assert type(expected) is type(actual) and len(expected) == len(actual)
        for a, b in zip(expected, actual):
            equal_tree(a, b)
    else:
        assert expected == actual


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        bundle = tiny_bundle(config["text_model_dir"])
        original_optimizer, original_ddp, original_rng = train.build_optimizer, train.DistributedDataParallel, checkpoint.restore_rng
        captured = {}
        def capture_optimizer(*a, **kw):
            captured["optimizer"] = original_optimizer(*a, **kw)
            return captured["optimizer"]
        def check_ddp(instance, *a, **kw):
            if config.get("resume_checkpoint"):
                saved = torch.load(config["resume_checkpoint"], map_location="cpu", weights_only=True)
                equal_tree(saved["state_dict"], instance.state_dict())
                equal_tree(saved["optimizer"], captured["optimizer"].state_dict())
                print("EXACT_MODEL_ADAMW_RESTORE_PASS", dist.get_rank(), flush=True)
            return original_ddp(instance, *a, **kw)
        def check_rng(state, device):
            original_rng(state, device)
            equal_tree(state, checkpoint.rng_state(device))
            print("EXACT_RNG_RESTORE_PASS", dist.get_rank(), flush=True)
        stage_root = Path(config["output_root"]) / "samsone_speech356m_token_gate_cpu_fixture"
        with patch.object(train, "build_optimizer", side_effect=capture_optimizer), \
             patch.object(train, "DistributedDataParallel", side_effect=check_ddp), \
             patch.object(checkpoint, "restore_rng", side_effect=check_rng):
            train.execute(config, torch.device("cpu"), model_bundle=bundle,
                          stage_root=stage_root, stage_token="cpu-fixture",
                          stop_after=int(sys.argv[2]) if len(sys.argv) > 2 else None)
        dist.barrier()
        if dist.get_rank() == 0:
            from samsone356m_speech_stage2_l14_28x2_token_gate.staging import cleanup
            cleanup(stage_root, "cpu-fixture")
    finally:
        dist.destroy_process_group()
