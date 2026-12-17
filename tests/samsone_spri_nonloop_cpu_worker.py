"""Actual Gloo/DDP production control flow; explicit tiny native-model fixture."""
import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
from unittest.mock import patch

spec=importlib.util.spec_from_file_location("code",Path(sysconfig.get_path("stdlib"))/"code.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules["code"]=module
original=importlib.util.find_spec
with patch("importlib.util.find_spec",lambda name,*a,**kw:None if name=="torchaudio.lib._torchaudio" else original(name,*a,**kw)):
    import torchaudio
import json
import torch
import torch.distributed as dist
from test_samsone_spri_nonloop import tiny_bundle
from samsone_spri_nonloop_baseline.train import execute

if __name__=="__main__":
    config=json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        if len(sys.argv)>2 and sys.argv[2]=="reference":
            from samsone_spri_nonloop_gradient_reference import run
            run(config["text_model_dir"],config["reference_output"])
        else:
            execute(config,torch.device("cpu"),model_bundle=tiny_bundle(config["text_model_dir"]),
                    stop_after=int(sys.argv[2]) if len(sys.argv)>2 else None)
    finally:dist.destroy_process_group()
