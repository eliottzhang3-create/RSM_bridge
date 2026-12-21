"""Strict model-only transfer from original MeSH final23086; never restore training state."""
from pathlib import Path
import torch
from samsone356m_mesh_l14_28x2.contract import (
    RECIPE as PARENT_RECIPE,ROUTE as PARENT_ROUTE,SCHEMA as PARENT_SCHEMA,
    geometry as parent_geometry,lrs_at as parent_lrs,PEAKS as PARENT_GROUPS)
from .contract import PUBLISHED_SHA256,digest,identity
from .model import frozen_digest,trainable_name

def restore_stage1(model,path):
    if not model._source_transfer_only:
        raise ValueError('Stage1 transfer requires the unextended original model inventory')
    path=Path(path)
    before=identity(path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if identity(path)!=before:raise ValueError('Stage1 source changed during model-only load')
    contract=saved.get('contract',{})
    g=parent_geometry(1477384)
    if (saved.get('schema_version')!=PARENT_SCHEMA or saved.get('route')!=PARENT_ROUTE
        or saved.get('stage')!='MESH' or saved.get('total_step')!=23086 or saved.get('cursor')!=[2,0]
        or saved.get('epochs')!=2 or saved.get('precision')!='float32' or saved.get('autocast') is not False
        or saved.get('grad_scaler','missing') is not None or contract.get('recipe')!=PARENT_RECIPE
        or contract.get('geometry')!=g or contract.get('context_limit')!=8192
        or contract.get('initialization',{}).get('sha256')!=PUBLISHED_SHA256
        or saved.get('contract_sha256')!=digest(contract)
        or saved.get('scheduler')!={'completed_updates':23086,'next_lrs':parent_lrs(23086,g)}):
        raise ValueError('requires original MeSH schema451/complete23086/two-epoch source contract')
    current,state=model.state_dict(),saved.get('state_dict',{})
    if set(current)!=set(state):raise ValueError('Stage1 complete model state inventory differs')
    initial_frozen=frozen_digest(model)
    if initial_frozen!=saved.get('frozen_sha256'):raise ValueError('Stage1 frozen checksum differs from published reference')
    for name,expected in current.items():
        value=state[name]
        if (not torch.is_tensor(value) or value.shape!=expected.shape or value.dtype!=expected.dtype
            or not bool(torch.isfinite(value).all())):
            raise ValueError('invalid Stage1 tensor: '+name)
        if not trainable_name(name) and not torch.equal(expected.detach().cpu(),value.cpu()):
            raise ValueError('Stage1 frozen parameter changed: '+name)
    aliases=['audio_lm.text_model.'+n for n in ('model.model.embed_tokens.weight','model.lm_head.weight','embedding_layer.weight')]
    if not all(torch.equal(state[aliases[0]],state[n]) for n in aliases):raise ValueError('Stage1 embedding/head aliases disagree')
    grouped={role:[] for role in PARENT_GROUPS}
    for name,p in model.named_parameters():
        if p.requires_grad:
            grouped['router' if '.routers.' in name else ('projector' if name.startswith('audio_lm.projector.') else 'lm')+('_no_decay' if p.ndim<2 or name.endswith('.bias') else '_decay')].append(dict(name=name,shape=list(p.shape),dtype=str(p.dtype)))
    if saved.get('optimizer_inventory')!=list(grouped.values()):raise ValueError('Stage1 named trainable parameter inventory differs')
    # No optimizer is constructed here; old moments/scheduler/RNG are not installed.
    model.load_state_dict(state,strict=True)
    for name,value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(),state[name].cpu()):raise ValueError('Stage1 value was not inherited: '+name)
    model.audit()
    if frozen_digest(model)!=initial_frozen:raise ValueError('frozen values changed during Stage1 transfer')
    return dict(status='STAGE1_MODEL_TRANSFER_PASS',source_identity=before,schema=PARENT_SCHEMA,
        source_route=PARENT_ROUTE,step=23086,source_contract_sha256=saved['contract_sha256'],source_code=contract.get('code'),
        state_entries=len(state),all_values_exact=True,learned_routers_inherited=True,frozen_sha256=initial_frozen,
        optimizer_loaded=False,scheduler_loaded=False,rng_loaded=False,data_cursor_loaded=False)
