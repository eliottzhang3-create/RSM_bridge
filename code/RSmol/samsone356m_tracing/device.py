"""Bind one inherited GPU before importing Torch in a fresh torchrun worker."""
import os
import sys
from .config import WORLD


def device_binding(env):
    try:
        rank,local,world,local_world=(int(env[k]) for k in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE'))
    except (KeyError,ValueError) as exc:
        raise ValueError('single-node four-process torchrun is required') from exc
    devices=env.get('CUDA_VISIBLE_DEVICES',','.join(map(str,range(WORLD)))).split(',')
    devices=[d.strip() for d in devices]
    if world!=WORLD or local_world!=WORLD or rank!=local or not 0<=rank<WORLD or len(devices)!=WORLD or len(set(devices))!=WORLD or any(not d or d=='-1' for d in devices):
        raise ValueError('expected four distinct inherited GPUs and four local ranks')
    return dict(rank=rank,local_rank=local,world_size=WORLD,worker_cuda_visible_devices=devices[rank],logical_device='cuda:0')


def bind():
    if 'torch' in sys.modules:raise RuntimeError('GPU binding must precede Torch import')
    value=device_binding(os.environ)
    os.environ['CUDA_VISIBLE_DEVICES']=value['worker_cuda_visible_devices']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    return value
