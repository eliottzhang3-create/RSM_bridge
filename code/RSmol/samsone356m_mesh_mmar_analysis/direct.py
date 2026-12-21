"""Direct MeSH collection on the current node: explicit CPU(default) or CUDA."""
import json
import platform
from . import config


def main(argv=None):
    p = config.parser(fixed_model='mesh')
    p.description = __doc__
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    a = config.resolve(p.parse_args(argv))
    if a.check_args:
        print(json.dumps(dict(status='PREVIEW_ONLY',mode='direct_no_scheduler',device=a.device,
            model='mesh',checkpoint=str(a.checkpoint),output_dir=str(a.output_dir),
            cpu_threads=1,vc_calls=0,baseline_rerun=False,
            numerical_checks='diagnostics_only; structural/finite/state checks retained'),ensure_ascii=False))
        return 0
    from samsone_stage1 import common
    from . import frontend
    common.offline()
    if a.device.startswith('cuda'):
        frontend.bind_gpu_environment()
    import torch
    from .worker import run_model
    if a.device == 'cpu':
        audit = dict(device='cpu',name=platform.processor() or 'CPU',count=0,
                     torch_cuda=torch.version.cuda,scheduler_used=False,cpu_threads=1)
    else:
        audit = dict(frontend.gpu(),scheduler_used=False)
    print(json.dumps(dict(status='DIRECT_EXECUTION',**audit),ensure_ascii=False),flush=True)
    run_model(a,audit,device=a.device,execution_mode='direct_current_node')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
