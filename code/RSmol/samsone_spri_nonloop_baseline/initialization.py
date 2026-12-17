"""Restore the trained Stage1 model unchanged; seal independent continuation state."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import torch

from .contract import RECIPE, code_identity, digest, identity, load_sealed, seal_json


def _native(args):
    from samsone_spri_stage1_eval import runtime, registry
    from .moe import SPRIMoE
    values = dict(vars(args), model=registry.KEY, step=11543)
    values.update(checkpoint=Path(args.checkpoint), initial_checkpoint=Path(args.initial_checkpoint))
    instance, audit = runtime.construct(SimpleNamespace(**values), device='cpu', dtype='float32')
    lm = instance.model.text_model.model
    probe = torch.randn(1,4,lm.config.hidden_size,generator=torch.Generator().manual_seed(1234))
    mask = torch.ones(1,4,dtype=torch.long)
    with runtime.mask_session(lm), torch.no_grad():
        before = lm(inputs_embeds=probe,attention_mask=mask,use_cache=False).logits.clone()
    for layer in lm.model.layers[5:25]:
        old = layer.mlp
        converted = SPRIMoE(old.shared_experts,0,initialize=False)
        converted.load_state_dict(old.state_dict(),strict=True)
        if any(not torch.equal(v,converted.state_dict()[n]) for n,v in old.state_dict().items()):
            raise ValueError('trained source MoE tensor changed')
        layer.mlp = converted
    try:
        with torch.no_grad():
            for layer in lm.model.layers[5:25]:layer.mlp.valid_mask=mask.bool()
            after=lm(inputs_embeds=probe,attention_mask=mask,use_cache=False).logits
            torch.testing.assert_close(before,after,rtol=0,atol=0)
    finally:
        for layer in lm.model.layers[5:25]:layer.mlp.last=layer.mlp.valid_mask=None
    return instance,dict(audit,nonloop_source_identity=dict(max_logit_error=float((before-after).abs().max()),
                        new_parameters=0,svd_executed=False,optimizer_restored=False))


def verify_artifact(root,binding=None):
    root=Path(root);seal=load_sealed(root/'initialization.json');actual=identity(root/'model.pt')
    if (seal.get('status')!='PASS' or binding is not None and seal['binding']!=binding
            or any(actual[k]!=seal['model'][k] for k in ('bytes','sha256'))):
        raise ValueError('nonloop artifact changed or belongs to another source')
    return seal


def ensure_artifact(args,cache_root):
    from .model import TrainingModel
    binding=dict(stage1_checkpoint=identity(args.checkpoint),released_checkpoint=identity(args.initial_checkpoint),
        recipe=RECIPE,code=code_identity(),text_config=identity(Path(args.text_model_dir)/'config.json'),
        whisper_config=identity(Path(args.whisper_dir)/'config.json'))
    root=Path(cache_root)/digest(binding)
    if root.exists():return verify_artifact(root,binding),root
    root.parent.mkdir(parents=True,exist_ok=True)
    lock=root.with_suffix('.lock');fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    try:
        from samsone_spri_stage1_data_prepare.io_utils import publish
        stage=Path(tempfile.mkdtemp(prefix=root.name+'.building-',dir=root.parent))
        instance,audit=_native(args);model=TrainingModel(instance.model)
        if audit['checkpoint_sha256']!=binding['stage1_checkpoint']['sha256']:
            raise ValueError('Stage1 source changed during restore')
        path=stage/'model.pt'
        with path.open('wb') as handle:
            torch.save({'state_dict':model.state_dict()},handle);handle.flush();os.fsync(handle.fileno())
        if identity(args.checkpoint)!=binding['stage1_checkpoint'] or identity(args.initial_checkpoint)!=binding['released_checkpoint']:
            raise ValueError('source checkpoint changed during initialization')
        seal_json(stage/'initialization.json',dict(status='PASS',binding=binding,model=identity(path),
            source_audit=audit,conversion=dict(new_parameters=0,svd_executed=False),trainability=model.audit()))
        verify_artifact(stage,binding);publish(stage,root)
        return verify_artifact(root,binding),root
    finally:lock.unlink()


def load_model(args,device):
    from .model import TrainingModel
    seal=verify_artifact(args.moe_initialization)
    instance,audit=_native(args)
    if audit['checkpoint_sha256']!=seal['binding']['stage1_checkpoint']['sha256']:
        raise ValueError('nonloop artifact has another trained Stage1 parent')
    model=TrainingModel(instance.model)
    value=torch.load(Path(args.moe_initialization)/'model.pt',map_location='cpu',weights_only=True,mmap=True)
    state=value['state_dict'];current=model.state_dict()
    if set(state)!=set(current):raise ValueError('nonloop initialized state inventory differs')
    for name,p in current.items():
        x=state[name]
        if x.shape!=p.shape or x.dtype!=p.dtype or not bool(torch.isfinite(x).all()) or not torch.equal(x,p):
            raise ValueError('nonloop initial state is not the unchanged trained parent: '+name)
    model.load_state_dict(state,strict=True)
    del value,state,current
    model.to(device);model.audit()
    return model,instance,dict(audit,nonloop_initialization_seal=seal['seal_sha256'])
