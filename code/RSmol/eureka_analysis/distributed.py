"""Allocated worker setup; imported Torch only after device.bind()."""
def initialize(binding,audit,identity,root):
    import datetime
    import torch
    import torch.distributed as dist
    from . import config,storage
    from .coordinator import model_identity
    device=torch.cuda.get_device_properties(0)
    if '5090' not in device.name: raise ValueError(f'expected allocated 5090, got {device.name}')
    if model_identity(audit)!=identity['model']: raise ValueError('model assets changed after coordinator freeze')
    dist.init_process_group('gloo',timeout=datetime.timedelta(hours=24))
    signature=dict(model=identity['model'],dtype=audit['precision'],torch=torch.__version__,name=device.name,
        uuid=str(getattr(device,'uuid',binding['worker_cuda_visible_devices'])))
    signatures=gather(signature)
    if (len({s['uuid'] for s in signatures})!=config.WORLD or any(
            {k:v for k,v in s.items() if k!='uuid'}!={k:v for k,v in signatures[0].items() if k!='uuid'} for s in signatures)):
        raise ValueError('workers disagree or do not use four distinct GPUs')
    storage.write_json(root/'model_report.json',dict(binding=binding,gpu_signatures=signatures,model=audit))
    torch.cuda.reset_peak_memory_stats()

def gather(value):
    import torch.distributed as dist
    from .config import WORLD
    values=[None]*WORLD;dist.all_gather_object(values,value);return values

def finish(root,identity,progress):
    import torch
    from . import storage
    all_progress=gather(progress)
    if any(p['completed']!=p['total'] for p in all_progress): raise ValueError('rank coverage incomplete')
    storage.write_json(root/'done.json',dict(status='PASS',run_sha256=identity['sha256'],
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),ranks=all_progress))
