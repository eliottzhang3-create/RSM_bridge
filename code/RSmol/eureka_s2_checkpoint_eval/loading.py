"""Model-only strict restore; never construct an optimizer or open training data."""
import importlib
from eureka_audio import common
from . import registry


def modules(key):
    package=registry.MODELS[key]['package']
    return tuple(importlib.import_module(package+'.'+n) for n in ('contract','model','adapters'))


def contract_check(saved,key):
    from mizar_s3_data_prepare.io_utils import digest
    training,_,adapters=modules(key);spec=registry.MODELS[key]
    c=saved.get('contract',{});g=c.get('geometry',{})
    expected=training.geometry(g.get('rows',0))
    if (saved.get('schema_version')!=spec['schema'] or saved.get('route')!=spec['route']
            or saved.get('total_step')!=registry.STEP or type(saved.get('total_step')) is not int
            or saved.get('cursor')!=[1,0] or saved.get('epochs')!=1
            or expected!=g or g['total_steps']!=registry.STEP or c.get('recipe')!=training.RECIPE
            or saved.get('contract_sha256')!=digest(c)
            or saved.get('adapter_config')!=adapters.AdapterConfig().to_dict()
            or saved.get('precision')!='bfloat16_mixed' or saved.get('autocast') is not True
            or saved.get('grad_scaler','missing') is not None
            or saved.get('scheduler')!={'completed_updates':registry.STEP,'next_lr_by_group':training.lrs_at(registry.STEP,g)}):
        raise ValueError('expected exact final step8526/one-epoch/schema/route/recipe/mixed-precision checkpoint')
    return dict(schema=spec['schema'],step=registry.STEP,route=spec['route'],cursor=[1,0],geometry=g,
        training_code_recorded=c.get('code'),training_dataset_seal_recorded=c.get('dataset_seal'),
        training_contract_sha256=saved['contract_sha256'],optimizer_restored=False,rng_restored=False,
        training_dataset_checked=False)


def restore_state(saved,wrapped,key,initialization):
    import torch
    training,model,_=modules(key)
    identity=contract_check(saved,key)
    actual_init={k:initialization[k] for k in ('small_files','shards','hf_revision')}
    if saved['contract'].get('initialization')!=actual_init:
        raise ValueError('checkpoint original Eureka initialization identity differs')
    state=saved.get('state_dict',{});current=wrapped.state_dict()
    if set(state)!=set(current):raise ValueError('checkpoint complete model state keys differ')
    for n,target in current.items():
        value=state[n]
        if (not torch.is_tensor(value) or value.shape!=target.shape or value.dtype!=target.dtype
                or not bool(torch.isfinite(value).all())):raise ValueError('invalid tensor: '+n)
        if not model.trainable_name(n) and not torch.equal(value,target):
            raise ValueError('frozen original tensor differs: '+n)
    aliases=('eureka.backbone.model.embed_tokens.weight','eureka.backbone.lm_head.weight')
    if not torch.equal(state[aliases[0]],state[aliases[1]]):raise ValueError('conflicting tied embedding/head values')
    if model.frozen_digest(wrapped)!=saved.get('frozen_sha256'):raise ValueError('frozen checkpoint digest differs')
    groups={name:[] for name in training.LR_GROUPS}
    for n,p in wrapped.named_parameters():
        role=model.parameter_group(n)
        if role!='frozen':groups[role].append(dict(name=n,shape=list(p.shape),dtype=str(p.dtype)))
    if saved.get('optimizer_inventory')!=list(groups.values()):raise ValueError('named training parameter inventory differs')
    if saved.get('adapter_config')!=wrapped.eureka.backbone.model.adapter_config.to_dict():
        raise ValueError('installed adapter configuration differs')
    wrapped.load_state_dict(state,strict=True)
    if any(not torch.equal(v,state[n]) for n,v in wrapped.state_dict().items()):
        raise ValueError('loaded model values differ')
    if wrapped.eureka.get_input_embeddings().weight is not wrapped.eureka.get_output_embeddings().weight:
        raise ValueError('embedding/head Parameter tie lost')
    wrapped.eval();inventory=wrapped.audit()
    return dict(**identity,strict_load=True,all_values_exact=True,frozen_verified=True,
        adapter_config=saved['adapter_config'],trainability=inventory,frozen_sha256=saved['frozen_sha256'])


def environment():
    from eureka_s2_singlepass_lora_baseline.preflight import environment_identity
    return environment_identity()


def load(a,device='cpu'):
    import torch
    from types import SimpleNamespace
    common.offline()
    env=environment();before=common.file_sha(a.checkpoint)
    # mmap avoids materializing unused AdamW moments from a full training file.
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    contract_check(saved,a.model)
    _,model,_=modules(a.model)
    wrapped,native,audit=model.build(SimpleNamespace(model_dir=a.model_dir),torch.device('cpu'))
    restored=restore_state(saved,wrapped,a.model,audit)
    if restored['trainability']['new_total']!=registry.MODELS[a.model]['added']:
        raise ValueError('production adapter parameter count differs')
    if common.file_sha(a.checkpoint)!=before:raise ValueError('checkpoint changed during load')
    del saved
    # Device conversion may replace Parameter objects in some PyTorch builds.
    # Refresh only the audit's original-object IDs from the already verified
    # frozen names; never change trainability, tensor dtype or learned values.
    original_names=[n for n,p in wrapped.named_parameters() if not model.trainable_name(n)]
    wrapped.to(device=torch.device(device))
    named=dict(wrapped.named_parameters())
    wrapped._original_parameter_ids={id(named[n]) for n in original_names}
    wrapped.eval();wrapped.audit()
    return dict(wrapped=wrapped,processor=native.processor,model_dir=a.model_dir,
        device=torch.device(device),key=a.model),dict(status='READY_FOR_GPU',environment=env,
        checkpoint_sha256=before,checkpoint=str(a.checkpoint),restore=restored,
        initialization={k:audit[k] for k in ('small_files','shards','hf_revision')})
