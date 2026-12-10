"""Two-rank Gloo fixture using the actual Eureka native trainer and BF16 path."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate_eureka_hybrid_options_answer import setup
setup()
import torch
import torch.distributed as dist
from eureka_hybrid_options_answer_fixture import tiny_bundle
from eureka_s2_l9_15attn2_l18_26x2_options_answer.train import execute

if __name__ == '__main__':
    config = json.loads(Path(sys.argv[1]).read_text())
    dist.init_process_group('gloo')
    try:
        execute(config,torch.device('cpu'),model_bundle=tiny_bundle(),
                stop_after=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    finally:
        dist.destroy_process_group()
