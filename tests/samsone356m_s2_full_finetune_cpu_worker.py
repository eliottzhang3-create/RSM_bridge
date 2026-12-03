"""Explicit CPU fixture: real native 32-layer LM/DDP/trainer; tiny audio encoder."""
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
from test_samsone356m_s2_full_finetune import tiny_bundle
from samsone356m_s2_full_finetune import train, checkpoint
from samsone356m_s2_full_finetune.train import execute
from samsone_s2_data_prepare.audio import AudioAuditor

if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        bundle = tiny_bundle(config["text_model_dir"])
        captured = {}
        def equal_tree(expected, actual):
            if torch.is_tensor(expected):
                assert torch.equal(expected, actual)
            elif isinstance(expected, dict):
                assert expected.keys() == actual.keys()
                for key in expected: equal_tree(expected[key], actual[key])
            elif isinstance(expected, (list, tuple)):
                assert type(expected) is type(actual) and len(expected) == len(actual)
                for left, right in zip(expected, actual): equal_tree(left, right)
            else:
                assert expected == actual
        build_optimizer = train.build_optimizer
        def optimizer_capture(*args, **kwargs):
            result = build_optimizer(*args, **kwargs)
            captured["optimizer"] = result
            return result
        ddp_type = train.DistributedDataParallel
        def ddp_check(instance, *args, **kwargs):
            # Production execute has loaded model/AdamW before creating DDP.
            if config.get("resume_checkpoint"):
                saved = torch.load(config["resume_checkpoint"], map_location="cpu", weights_only=True)
                equal_tree(saved["state_dict"], instance.state_dict())
                equal_tree(saved["optimizer"], captured["optimizer"].state_dict())
                print("EXACT_MODEL_ADAMW_RESTORE_PASS", dist.get_rank(), flush=True)
            return ddp_type(instance, *args, **kwargs)
        restore_rng = checkpoint.restore_rng
        def rng_check(state, device):
            restore_rng(state, device)
            equal_tree(state, checkpoint.rng_state(device))
            print("EXACT_RNG_RESTORE_PASS", dist.get_rank(), flush=True)
        original_stat, checks = AudioAuditor.stat, [0]
        def node_mount(path):
            resolved, stamp = original_stat(path)
            checks[0] += 1
            shift = 10000 * (dist.get_rank() + 1)
            return resolved, dict(stamp, device=stamp["device"] + shift, inode=stamp["inode"] + shift)
        # Sealed input/index were created on a different synthetic mount. The
        # production admission and final verification must accept this node's
        # device/inode while still checking size/mtime and all artifact seals.
        with patch.object(AudioAuditor, "stat", side_effect=node_mount), \
             patch.object(train, "build_optimizer", side_effect=optimizer_capture), \
             patch.object(train, "DistributedDataParallel", side_effect=ddp_check), \
             patch.object(checkpoint, "restore_rng", side_effect=rng_check):
            execute(config, torch.device("cpu"), model_bundle=bundle,
                    stop_after=int(sys.argv[2]) if len(sys.argv) > 2 else None)
        if dist.get_rank() == 0:
            assert checks[0] > 0
            print("MOUNT_LOCAL_STAT_FIXTURE_PASS", checks[0], flush=True)
    finally:
        dist.destroy_process_group()
