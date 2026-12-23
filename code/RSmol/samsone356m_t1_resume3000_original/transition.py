"""Explicit full-state migration from the unchanged original T1 producer."""
import json
from pathlib import Path
import torch
from . import contract as c
from .contract import digest,identity


def source_spec():
    return json.loads((c.PACKAGE/'source_contract_491.json').read_text(encoding='utf-8'))


def consumed_rows(step,g):
    epoch,offset=c.cursor(step,g)
    return epoch*g['rows']+min(offset*g['global_batch_size'],g['rows'])


def source_binding(args,index,environment):
    """Reconstruct historical admission independently of checkpoint fields."""
    from samsone356m_t1_nonloop_epoch2_permute import contract as old
    spec=source_spec()
    if old.code_identity()!=spec['code'] or old.RECIPE!=spec['recipe']:
        raise ValueError('original T1 producer changed; refusing source migration')
    assets={str(p.resolve()):identity(p) for p in (Path(old.DEFAULT_TEXT)/'config.json',
        Path(args.whisper_dir)/'config.json',Path(args.whisper_dir)/'preprocessor_config.json')}
    if identity(Path(args.text_model_dir)/'config.json')!=identity(Path(old.DEFAULT_TEXT)/'config.json'):
        raise ValueError('source/continuation LM assets differ')
    return dict(recipe=spec['recipe'],code=spec['code'],geometry=c.geometry(index['rows']),
        index_seal=index['seal_sha256'],dataset_seal=index['binding']['dataset_seal'],
        initialization=identity(args.checkpoint),assets=assets,context_limit=8192,environment=environment)


def validate_source(saved,model,optimizer,binding):
    from samsone356m_t1_nonloop_epoch2_permute.checkpoint import validate
    spec=source_spec()
    if (saved.get('schema_version')!=spec['schema'] or saved.get('route')!=spec['route']
            or saved.get('stage')!=spec['stage'] or saved.get('total_step')!=c.SOURCE_STEP
            or binding.get('recipe')!=spec['recipe'] or binding.get('code')!=spec['code']):
        raise ValueError('requires original T1 full-state checkpoint at step3000')
    actual=saved.get('contract',{})
    if actual!=binding:
        fields=sorted(k for k in set(actual)|set(binding) if actual.get(k)!=binding.get(k)) if isinstance(actual,dict) else ['contract_type']
        raise ValueError('original T1 checkpoint binding differs in: '+', '.join(fields))
    step=validate(saved,model,optimizer,binding)
    epoch,offset=c.cursor(step,binding['geometry'])
    if epoch!=1:raise ValueError('source must be inside the second epoch')
    return step


def load_source(config,model,optimizer,rank):
    path=Path(config['source_checkpoint'])
    if identity(path)!=config['source_identity']:raise ValueError('source changed after admission')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if identity(path)!=config['source_identity']:raise ValueError('source changed while loading')
    step=validate_source(saved,model,optimizer,config['source_contract'])
    model.load_state_dict(saved['state_dict'],strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    return step,saved['random_state_by_rank'][rank]


def lineage(path,source_identity,binding):
    step=c.SOURCE_STEP;g=binding['geometry']
    return dict(source_path=str(Path(path).resolve()),source_identity=source_identity,
        source_schema=source_spec()['schema'],source_step=step,source_cursor=list(c.cursor(step,g)),
        source_contract_sha256=digest(binding),source_code=binding['code'],
        history_rows=consumed_rows(step,g),remaining_rows=c.EPOCHS*g['rows']-consumed_rows(step,g),
        remaining_updates=g['total_steps']-step,option_order_after_source='original',
        state='full model/four named Adam groups/nextLR/per-rank RNG/cursor retained')
