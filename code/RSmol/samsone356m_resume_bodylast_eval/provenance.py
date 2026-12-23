"""Read-only source identity admission; final4264 is the only model restored."""
import json
from pathlib import Path
import re
from samsone_stage1 import common
from . import registry


def stamp(value):
    return (isinstance(value,dict) and set(value)=={'bytes','sha256'} and type(value['bytes']) is int
        and value['bytes']>0 and re.fullmatch('[0-9a-f]{64}',str(value['sha256'])))


def canonical(path):
    value=str(path).replace('\\','/')
    alias='/mnt/cloudstorfs/sjtu_home/jinwei.zhang'
    if value==alias or value.startswith(alias+'/'):value='/hpc_stor03/sjtu_home/jinwei.zhang'+value[len(alias):]
    return value


def specification(model):
    spec=registry.MODELS[model]
    name='source_contract_491.json' if spec['schema']==499 else 'source_contract_498.json'
    return json.loads((common.ROOT/spec['package']/name).read_text(encoding='utf-8'))


def recorded(contract,model):
    """Validate recorded ancestry without accessing source assets or model libs."""
    spec=registry.MODELS[model];source=specification(model);geometry=contract['geometry']
    if (not re.fullmatch('[0-9a-f]{64}',str(contract.get('dataset_seal')))
            or not re.fullmatch('[0-9a-f]{64}',str(contract.get('code')))):
        raise ValueError('sealed training dataset and code identities required')
    if not isinstance(geometry,dict) or any(type(geometry.get(k)) is not int or geometry[k]<=0 for k in ('rows','steps_per_epoch','global_batch_size','total_steps')):
        raise ValueError('valid recorded training geometry required')
    registry.source_fields(model,contract.get('initialization'),contract.get('base_initialization'))
    if spec['schema']==499:
        value=contract.get('continuation',{})
        fields={'source_path','source_identity','source_schema','source_step','source_cursor','source_contract_sha256',
            'source_code','history_rows','remaining_rows','remaining_updates','option_order_after_source','state'}
        epoch,offset=divmod(3000,geometry['steps_per_epoch'])
        history=epoch*geometry['rows']+min(offset*geometry['global_batch_size'],geometry['rows'])
        if (not isinstance(value,dict) or set(value)!=fields or not stamp(value.get('source_identity'))
                or canonical(value['source_path'])!=spec['provenance_checkpoint']
                or (value['source_schema'],value['source_step'],value['source_cursor'])!=(491,3000,[epoch,offset])
                or epoch!=1 or value['source_code']!=source['code']
                or not re.fullmatch('[0-9a-f]{64}',str(value['source_contract_sha256']))
                or (value['history_rows'],value['remaining_rows'],value['remaining_updates'])!=
                   (history,2*geometry['rows']-history,geometry['total_steps']-3000)
                or value['option_order_after_source']!='original'
                or value['state']!='full model/four named Adam groups/nextLR/per-rank RNG/cursor retained'):
            raise ValueError('schema499 exact491 step3000 continuation lineage differs')
        return dict(continuation_recorded=value,provenance_identity_recorded=value['source_identity'])
    if 'continuation' in contract:raise ValueError('schema498 is step214 model initialization, not3000 continuation')
    return dict(continuation_recorded=None,provenance_identity_recorded=contract['initialization'])


def verify(args,saved,published_identity):
    import torch
    from importlib import import_module
    model=args.model;spec=registry.MODELS[model];expected=specification(model)
    target=saved['contract'];fields=recorded(target,model)
    training=import_module(spec['package']+'.contract')
    before=training.identity(args.provenance_checkpoint)
    if before!=fields['provenance_identity_recorded']:raise ValueError('source checkpoint bytes/SHA differs from final4264 ancestry')
    source=torch.load(args.provenance_checkpoint,map_location='cpu',weights_only=True,mmap=True)
    binding=source.get('contract',{});geometry=target['geometry']
    source_step=3000 if spec['schema']==499 else 214
    schema=expected['schema'] if spec['schema']==499 else expected['schema_version']
    if (not isinstance(binding,dict)
            or (source.get('schema_version'),source.get('route'),source.get('stage'),source.get('total_step'))!=
               (schema,expected['route'],expected['stage'],source_step)
            or binding.get('recipe')!=expected['recipe'] or binding.get('code')!=expected['code']
            or source.get('contract_sha256')!=training.digest(binding)
            or binding.get('geometry')!=geometry or binding.get('dataset_seal')!=target['dataset_seal']
            or binding.get('initialization')!=published_identity or binding.get('context_limit')!=8192
            or source.get('cursor')!=list(divmod(source_step,geometry['steps_per_epoch']))
            or source.get('epochs')!=2 or source.get('precision')!='float32' or source.get('autocast') is not False
            or source.get('grad_scaler','missing') is not None
            or source.get('scheduler')!=dict(completed_updates=source_step,next_lrs=training.lrs_at(source_step,geometry))
            or source.get('optimizer_inventory')!=saved['optimizer_inventory']
            or source.get('frozen_sha256')!=saved['frozen_sha256']):
        raise ValueError('source checkpoint producer/recipe/dataset/geometry/frozen/inventory identity differs')
    if spec['schema']==499:
        lineage=fields['continuation_recorded']
        if (lineage['source_contract_sha256']!=source['contract_sha256'] or target['initialization']!=published_identity):
            raise ValueError('schema499 source contract or published ancestor differs')
    del source
    if training.identity(args.provenance_checkpoint)!=before:raise ValueError('source changed while verifying provenance')
    return dict(status='PASS',source_schema=schema,source_step=source_step,source_identity=before,
        source_contract_verified=True,source_model_restored=False,source_training_state_restored=False,
        published_identity=published_identity)


def validate_restored(restored,model):
    contract=dict(geometry=restored.get('geometry'),initialization=restored.get('initialization_recorded'),
        dataset_seal=restored.get('training_dataset_seal_recorded'),code=restored.get('training_code_recorded'))
    if registry.MODELS[model]['schema']==499:contract['continuation']=restored.get('continuation_recorded')
    expected=recorded(contract,model)
    if any(restored.get(k)!=v for k,v in expected.items()):raise ValueError('saved lineage differs from restored metadata')
    admission=restored.get('provenance_admission',{})
    schema,step=(491,3000) if registry.MODELS[model]['schema']==499 else (498,214)
    if (admission.get('status')!='PASS' or admission.get('source_schema')!=schema or admission.get('source_step')!=step
            or admission.get('source_identity')!=expected['provenance_identity_recorded']
            or admission.get('source_contract_verified') is not True or admission.get('source_model_restored') is not False
            or admission.get('source_training_state_restored') is not False or not stamp(admission.get('published_identity'))
            or admission['published_identity']['sha256']!=registry.PUBLISHED_SHA256
            or schema==491 and restored['initialization_recorded']!=admission['published_identity']):
        raise ValueError('saved read-only source admission differs')
