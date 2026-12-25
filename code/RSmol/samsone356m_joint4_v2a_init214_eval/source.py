"""Admit original505 step214 lineage read-only before target model restoration."""
import importlib
from samsone_stage1 import common
from . import registry


def verify(args,target):
    import torch
    from samsone_stage1.runtime import tensor_fingerprint
    training=importlib.import_module(registry.MODELS[args.model]['package']+'.contract')
    spec=registry.SOURCE
    if (training.SOURCE_CONTRACT!=spec or target['contract']['recipe']['source_model_contract_sha256']!=training.digest(spec)
            or target['contract']['recipe']['source_model_step']!=214):raise ValueError('fixed original214 snapshot/restart binding differs')
    before=training.identity(args.initial_checkpoint)
    if before!=target['contract']['initialization']:raise ValueError('source214 bytes/SHA differs from target recorded initialization')
    saved=torch.load(args.initial_checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if not isinstance(saved,dict) or not isinstance(saved.get('contract'),dict):raise ValueError('complete original505 step214 source required')
    c=saved['contract'];ancestor=c.get('initialization')
    if (saved.get('schema_version')!=spec['schema'] or saved.get('route')!=spec['route'] or saved.get('stage')!=spec['stage']
            or type(saved.get('total_step')) is not int or saved['total_step']!=214
            or c.get('recipe')!=spec['recipe'] or c.get('code')!=spec['code'] or saved.get('contract_sha256')!=training.digest(c)
            or c.get('geometry')!=spec['geometry'] or saved.get('cursor')!=spec['cursor']
            or saved.get('training_phase')!=spec['training_phase'] or saved.get('scheduler')!=spec['scheduler']
            or saved.get('epochs')!=4 or saved.get('text_epochs')!=[1,2,3,4] or saved.get('precision')!='float32'
            or saved.get('autocast') is not False or saved.get('grad_scaler','missing') is not None
            or not registry.stamp(ancestor) or ancestor['sha256']!=registry.PUBLISHED_SHA256
            or c.get('context_limit')!=8192 or c.get('dataset_seal')!=target['contract']['dataset_seal']
            or saved.get('frozen_sha256')!=target['frozen_sha256']
            or saved.get('optimizer_inventory')!=target['optimizer_inventory']):
        raise ValueError('original505 step214 contract/code/geometry/phase/ancestor/dataset/frozen/inventory differs')
    state=saved.get('state_dict',{});final=target['state_dict']
    if not isinstance(state,dict) or set(state)!=set(final):raise ValueError('source214 complete model inventory differs')
    model=importlib.import_module(registry.MODELS[args.model]['package']+'.model');frozen={}
    for name,value in state.items():
        expected=final[name]
        if (not torch.is_tensor(value) or value.shape!=expected.shape or value.dtype!=expected.dtype
                or value.is_floating_point() and value.dtype!=torch.float32 or not bool(torch.isfinite(value).all())):
            raise ValueError('source214 FP32/shape/finite differs: '+name)
        if not model.trainable_name(name):
            if not torch.equal(value,expected):raise ValueError('frozen target values differ from original214: '+name)
            frozen[name]=tensor_fingerprint(value)
    aliases=['audio_lm.text_model.'+n for n in ('model.model.embed_tokens.weight','model.lm_head.weight','embedding_layer.weight')]
    if not all(torch.equal(state[aliases[0]],state[n]) for n in aliases) or common.sha(frozen)!=saved['frozen_sha256']:
        raise ValueError('source214 tied aliases/frozen checksum differs')
    del saved
    if training.identity(args.initial_checkpoint)!=before:raise ValueError('source214 changed during admission')
    return dict(status='PASS',source_schema=505,source_step=214,source_route=spec['route'],source_code=spec['code'],
        source_identity=before,source_contract_snapshot_sha256=common.sha(spec),source_dataset_seal=c['dataset_seal'],
        published_ancestor_sha256=ancestor['sha256'],source_model_loaded_for_construction=True,source_training_state_restored=False)
