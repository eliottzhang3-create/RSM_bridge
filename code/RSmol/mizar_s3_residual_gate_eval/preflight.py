"""CPU-only admission, once per explicit checkpoint; no model construction."""
from . import runtime,sources


def check(args):
    runtime.read_checkpoint(args)
    saved = args._checkpoint_payload
    c = saved['contract']
    sources.verify(args.eval_variant,args.route_root)
    result = dict(status='READY_FOR_GPU',target=args.eval_variant,checkpoint=str(args.checkpoint),
        checkpoint_step=saved['total_step'],total_steps=c['geometry']['total_steps'],
        training_rows=c['geometry']['rows'],checkpoint_epoch=saved['epoch'],next_optimizer_step=saved['next_optimizer_step'],
        training_code_sha256_recorded=c.get('code_sha256'),contract_sha256_recorded=saved.get('contract_sha256'),
        training_sha_gate=False,source_root=str(args.route_root),
        scope='CPU checkpoint/runtime/architecture; tensor values and CUDA pending')
    vars(args).pop('_checkpoint_payload',None)
    return result
