"""Read-only495 provenance: original geometry/LRs/groups, never E3/E4 ones."""
import importlib
import json
import re
from . import registry


def stamp(value):
    return (isinstance(value,dict) and set(value)=={'bytes','sha256'} and type(value['bytes']) is int
        and value['bytes']>0 and re.fullmatch('[0-9a-f]{64}',str(value['sha256'])))


def specification(model):
    if model not in registry.MODELS:raise ValueError('unknown model')
    return json.loads((registry.PACKAGE/'source_contract_495.json').read_text(encoding='utf-8'))


def recorded(contract,model):
    if (not re.fullmatch('[0-9a-f]{64}',str(contract.get('dataset_seal')))
            or not re.fullmatch('[0-9a-f]{64}',str(contract.get('code')))
            or contract.get('geometry')!=registry.CONTRACTS[model]['geometry'] or 'continuation' in contract):
        raise ValueError('exact sealed E3/E4 model initialization geometry required')
    registry.source_fields(model,contract.get('initialization'),contract.get('base_initialization'))
    return dict(continuation_recorded=None,provenance_identity_recorded=contract['initialization'])


def source_inventory(state):
    """Rebuild495 five named groups from source tensors; target has7/9/11."""
    roles=('projector_decay','projector_no_decay','lm_decay','lm_no_decay','router')
    groups={r:[] for r in roles}
    aliases={'audio_lm.text_model.'+n for n in ('model.model.embed_tokens.weight','model.lm_head.weight','embedding_layer.weight')}
    for name,value in state.items():
        if not name.startswith(('audio_lm.projector.','audio_lm.text_model.')) or name in aliases:continue
        role='router' if '.model.model.routers.' in name else ('projector' if name.startswith('audio_lm.projector.') else 'lm')+('_no_decay' if value.ndim<2 else '_decay')
        groups[role].append(dict(name=name,shape=list(value.shape),dtype=str(value.dtype)))
    return list(groups.values())


def verify(args,saved,published_identity):
    import torch
    from samsone_stage1.runtime import tensor_fingerprint
    model=args.model;expected=specification(model);target=saved['contract'];fields=recorded(target,model)
    training=importlib.import_module(registry.MODELS[model]['package']+'.contract')
    source_training=importlib.import_module('samsone356m_mesh_l14_28x2_epoch2_permute.contract')
    before=training.identity(args.provenance_checkpoint)
    if before!=fields['provenance_identity_recorded']:raise ValueError('source495 bytes/SHA differs from target initialization')
    source=torch.load(args.provenance_checkpoint,map_location='cpu',weights_only=True,mmap=True)
    binding=source.get('contract',{});geometry=source_training.geometry(target['geometry']['rows'])
    if (source_training.RECIPE!=expected['recipe'] or not isinstance(binding,dict)
            or (source.get('schema_version'),source.get('route'),source.get('stage'),source.get('total_step'))!=
               (495,expected['route'],expected['stage'],4264)
            or binding.get('recipe')!=expected['recipe'] or binding.get('code')!=expected['code']
            or source.get('contract_sha256')!=training.digest(binding)
            or binding.get('geometry')!=geometry or binding.get('dataset_seal')!=target['dataset_seal']
            or binding.get('initialization')!=published_identity or binding.get('context_limit')!=8192
            or source.get('cursor')!=[2,0] or source.get('epochs')!=2 or source.get('precision')!='float32'
            or source.get('autocast') is not False or source.get('grad_scaler','missing') is not None
            or source.get('scheduler')!=dict(completed_updates=4264,next_lrs=source_training.lrs_at(4264,geometry))
            or source.get('frozen_sha256')!=saved['frozen_sha256']):
        raise ValueError('source495 producer/recipe/dataset/original geometry/scheduler/frozen identity differs')
    state=source.get('state_dict',{});target_state=saved['state_dict']
    target_base={n:v for n,v in target_state.items() if '.model.model.acoustic.' not in n and '.model.model.repool.' not in n}
    aliases={'audio_lm.text_model.'+n for n in ('model.model.embed_tokens.weight','model.lm_head.weight','embedding_layer.weight')}
    frozen={}
    for name,value in state.items():
        if (name not in target_base or not torch.is_tensor(value) or value.shape!=target_base[name].shape
                or value.dtype!=target_base[name].dtype or value.is_floating_point() and value.dtype!=torch.float32
                or not bool(torch.isfinite(value).all())):raise ValueError('source495 state inventory/shape/FP32/finite differs')
        if name in aliases or not name.startswith(('audio_lm.projector.','audio_lm.text_model.')):
            if not torch.equal(value,target_base[name]):raise ValueError('source495 frozen values differ from target')
            frozen[name]=tensor_fingerprint(value)
    if (set(state)!=set(target_base) or source.get('optimizer_inventory')!=source_inventory(state)
            or training.digest(frozen)!=source['frozen_sha256']):raise ValueError('source495 original five-group inventory/frozen checksum differs')
    del source
    if training.identity(args.provenance_checkpoint)!=before:raise ValueError('source changed during read-only admission')
    return dict(status='PASS',source_schema=495,source_step=4264,source_identity=before,
        source_contract_verified=True,source_model_restored=False,source_training_state_restored=False,published_identity=published_identity)


def validate_restored(restored,model):
    expected=recorded(dict(geometry=restored.get('geometry'),initialization=restored.get('initialization_recorded'),
        dataset_seal=restored.get('training_dataset_seal_recorded'),code=restored.get('training_code_recorded')),model)
    if any(restored.get(k)!=v for k,v in expected.items()):raise ValueError('saved source495 lineage differs')
    a=restored.get('provenance_admission',{})
    if (a.get('status')!='PASS' or a.get('source_schema')!=495 or a.get('source_step')!=4264
            or a.get('source_identity')!=expected['provenance_identity_recorded'] or a.get('source_contract_verified') is not True
            or a.get('source_model_restored') is not False or a.get('source_training_state_restored') is not False
            or not stamp(a.get('published_identity')) or a['published_identity']['sha256']!=registry.PUBLISHED_SHA256):
        raise ValueError('saved read-only495 admission differs')
