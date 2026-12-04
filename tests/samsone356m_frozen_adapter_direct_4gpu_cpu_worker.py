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
from contextlib import ExitStack
import shutil
import torch
import torch.distributed as dist
from samsone356m_frozen_adapter_direct_4gpu_fixture import tiny_bundle
from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.train import execute
from samsone_s2_data_prepare.audio import AudioAuditor
from samsone_stage1 import audio

if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        bundle = tiny_bundle(config["text_model_dir"])
        original_stat, checks = AudioAuditor.stat, [0]
        def node_mount(path):
            resolved, stamp = original_stat(path)
            checks[0] += 1
            shift = 10000 * (dist.get_rank() + 1)
            return resolved, dict(stamp, device=stamp["device"] + shift, inode=stamp["inode"] + shift)
        # Sealed input/index were created on a different synthetic mount. The
        # production admission and final verification must accept this node's
        # device/inode while still checking size/mtime and all artifact seals.
        seen = []
        load = audio.load_audio
        from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.data import Records
        records = Records(config["index_dir"])
        try:
            allowed = {Path(records[i]["path"]).resolve() for i in range(len(records))}
        finally:
            records.close()
        def direct_read(path, **kwargs):
            assert Path(path).resolve() in allowed, path
            seen.append(str(path))
            return load(path, **kwargs)
        with ExitStack() as stack:
            stack.enter_context(patch.object(AudioAuditor, "stat", side_effect=node_mount))
            stack.enter_context(patch.object(audio, "load_audio", side_effect=direct_read))
            stack.enter_context(patch.object(shutil, "copyfile", side_effect=AssertionError("no audio copying")))
            stack.enter_context(patch.object(shutil, "rmtree", side_effect=AssertionError("no staging cleanup")))
            execute(config, torch.device("cpu"), model_bundle=bundle,
                    stop_after=int(sys.argv[2]) if len(sys.argv) > 2 else None)
        assert seen, "rank must decode audio directly"
        print("DIRECT_READ_WITHOUT_COPY_PASS", dist.get_rank(), len(seen), flush=True)
        if dist.get_rank() == 0:
            assert checks[0] > 0
            print("MOUNT_LOCAL_STAT_FIXTURE_PASS", checks[0], flush=True)
    finally:
        dist.destroy_process_group()
