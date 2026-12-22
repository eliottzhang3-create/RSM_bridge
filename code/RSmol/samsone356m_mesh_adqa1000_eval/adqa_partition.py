"""Bind sealed ADQA1000 selection; aggregate original v3 decisions without new parsing."""
import hashlib
from pathlib import Path
import re
from mizar_s3_data_prepare.io_utils import digest,loads
from samsone_s2_adqa_upgrade.schema import FORMAT,POLICY,FILES,COUNT,ADQA_ROWS
from samsone_stage1 import common
from . import registry

VERSION='sealed_adqa1000_nonselected2000_v1'
ARTIFACT='adqa_partition.json'
SELECTED='selected_train_1000'
NONSELECTED='nonselected_2000'
SPLITS={'adqa_selected.jsonl':SELECTED,'adqa_reference_remaining.jsonl':NONSELECTED}


def _valid_stamp(value):
    return (isinstance(value,dict) and set(value)=={'bytes','sha256'}
        and type(value['bytes']) is int and value['bytes']>0
        and re.fullmatch('[0-9a-f]{64}',str(value['sha256'])))


def _file(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise ValueError('regular nonsymlink metadata required: '+str(path))
    before=path.stat();raw=path.read_bytes();after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or len(raw)!=before.st_size:
        raise ValueError('ADQA partition asset changed while reading: '+str(path))
    return raw,dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def _inputs(args):
    root=args.training_data_dir
    raw,manifest_stamp=_file(root/'manifest.json');manifest=loads(raw.decode('utf-8-sig'))
    if (manifest.get('status')!='PASS' or manifest.get('format')!=FORMAT or manifest.get('policy')!=POLICY
            or manifest.get('seal_sha256')!=digest({k:v for k,v in manifest.items() if k!='seal_sha256'})
            or type(manifest.get('rows')) is not int or manifest['rows']<=0
            or set(manifest.get('files',{}))!=set(FILES)
            or not all(_valid_stamp(v) for v in manifest['files'].values())):
        raise ValueError('valid sealed S2-v3 ADQA1000 manifest required')
    original=manifest.get('binding',{}).get('adqa_metadata',{})
    if not _valid_stamp({k:v for k,v in original.items() if k!='path'}) or not isinstance(original.get('path'),str):
        raise ValueError('manifest must bind original ADQA metadata bytes/SHA')
    stamps={};contents={}
    for name in SPLITS:
        contents[name],stamps[name]=_file(root/name)
        if stamps[name]!=manifest['files'][name]:raise ValueError('sealed ADQA split bytes/SHA differ: '+name)
    # Read only these three small metadata artifacts. No training train.json,
    # index/selection/audio inventory, original AVQA or audio content is opened.
    return manifest,manifest_stamp,stamps,contents


def assets(args):
    manifest,stamp,files,_=_inputs(args)
    return dict(adqa_training_manifest_sha256=stamp['sha256'],
        adqa_selected_sha256=files['adqa_selected.jsonl']['sha256'],
        adqa_nonselected_sha256=files['adqa_reference_remaining.jsonl']['sha256'],
        adqa_training_dataset_seal_sha256=manifest['seal_sha256'])


def _audio_overlap(catalog,members):
    by_group={SELECTED:set(),NONSELECTED:set()}
    for row,member in zip(catalog,members):
        sha=row.get('audio_source_sha256')
        if not re.fullmatch('[0-9a-f]{64}',str(sha)):raise ValueError('ADQA encoded audio SHA required')
        by_group[member['split']].add(sha)
    shared=by_group[SELECTED]&by_group[NONSELECTED]
    return dict(selected_unique_encoded_audio=len(by_group[SELECTED]),nonselected_unique_encoded_audio=len(by_group[NONSELECTED]),
        shared_encoded_audio=len(shared),shared_encoded_audio_sha256=sorted(shared),
        interpretation='question-level nonselection; not a claim of audio-level disjointness')


def prepare(args,catalog):
    if len(catalog)!=ADQA_ROWS:raise ValueError('ADQA partition requires complete original3000 catalog')
    manifest,stamp,files,contents=_inputs(args)
    _,metadata=_file(args.metadata_json)
    if metadata!={k:v for k,v in manifest['binding']['adqa_metadata'].items() if k!='path'}:
        raise ValueError('ADQA eval.jsonl differs from training selection source metadata')
    members={}
    for name,group in SPLITS.items():
        previous=-1;seen_ids=set();items=contents[name].decode('utf-8-sig').splitlines()
        expected=COUNT if group==SELECTED else ADQA_ROWS-COUNT
        if len(items)!=expected:raise ValueError('ADQA selected/nonselected split size differs')
        for raw in items:
            item=loads(raw);index=item.get('source_row_index');record=item.get('metadata')
            if (set(item)!={'source_row_index','source_record_sha256','metadata'} or type(index) is not int
                    or not previous<index<ADQA_ROWS or index in members or not isinstance(record,dict)
                    or record.get('id') in seen_ids or item['source_record_sha256']!=digest(record)
                    or catalog[index]['official_record']!=record or catalog[index]['id']!=record['id']):
                raise ValueError('ADQA split ID/order/metadata/coverage differs from original catalog')
            members[index]=dict(row_index=index,id=record['id'],source_record_sha256=item['source_record_sha256'],split=group)
            previous=index;seen_ids.add(record['id'])
    if set(members)!=set(range(ADQA_ROWS)):raise ValueError('ADQA split must partition all3000 original indices')
    ordered=[members[i] for i in range(ADQA_ROWS)]
    value=dict(version=VERSION,training_dataset_format=FORMAT,training_dataset_seal_sha256=manifest['seal_sha256'],
        training_rows=manifest['rows'],training_manifest=stamp,split_files=files,source_metadata=metadata,
        selected_rows=COUNT,nonselected_rows=ADQA_ROWS-COUNT,total_rows=ADQA_ROWS,members=ordered,
        audio_overlap=_audio_overlap(catalog,ordered))
    value['seal_sha256']=common.sha(value)
    validate(value,catalog)
    if assets(args)!=asset_fields(value):raise ValueError('ADQA partition metadata changed during admission')
    return value


def asset_fields(partition):
    return dict(adqa_training_manifest_sha256=partition['training_manifest']['sha256'],
        adqa_selected_sha256=partition['split_files']['adqa_selected.jsonl']['sha256'],
        adqa_nonselected_sha256=partition['split_files']['adqa_reference_remaining.jsonl']['sha256'],
        adqa_training_dataset_seal_sha256=partition['training_dataset_seal_sha256'])


def bind_checkpoint(restored,partition):
    registry.dataset_fields(restored)
    if (restored['training_dataset_seal_recorded']!=partition['training_dataset_seal_sha256']
            or restored.get('geometry',{}).get('rows')!=partition['training_rows']):
        raise ValueError('ADQA split manifest is not the dataset sealed into this checkpoint')


def validate(partition,catalog,config=None):
    fields={'version','training_dataset_format','training_dataset_seal_sha256','training_rows','training_manifest',
        'split_files','source_metadata','selected_rows','nonselected_rows','total_rows','members','audio_overlap','seal_sha256'}
    if (not isinstance(partition,dict) or set(partition)!=fields or partition['version']!=VERSION
            or partition['training_dataset_format']!=FORMAT
            or not re.fullmatch('[0-9a-f]{64}',str(partition['training_dataset_seal_sha256']))
            or type(partition['training_rows']) is not int or partition['training_rows']<=0
            or partition['seal_sha256']!=common.sha({k:v for k,v in partition.items() if k!='seal_sha256'})
            or (partition['selected_rows'],partition['nonselected_rows'],partition['total_rows'])!=(COUNT,ADQA_ROWS-COUNT,ADQA_ROWS)
            or not _valid_stamp(partition['training_manifest']) or not _valid_stamp(partition['source_metadata'])
            or set(partition['split_files'])!=set(SPLITS) or not all(_valid_stamp(v) for v in partition['split_files'].values())
            or len(catalog)!=ADQA_ROWS or len(partition['members'])!=ADQA_ROWS):
        raise ValueError('saved ADQA partition schema/seal/size identity differs')
    counts={SELECTED:0,NONSELECTED:0};ids=set()
    for i,(sample,member) in enumerate(zip(catalog,partition['members'])):
        if (set(member)!={'row_index','id','source_record_sha256','split'} or member['row_index']!=i
                or member['id']!=sample['id'] or member['id'] in ids or member['split'] not in counts
                or member['source_record_sha256']!=digest(sample['official_record'])):
            raise ValueError('saved ADQA split membership differs from original row/ID/metadata')
        ids.add(member['id']);counts[member['split']]+=1
    if counts!={SELECTED:COUNT,NONSELECTED:ADQA_ROWS-COUNT} or partition['audio_overlap']!=_audio_overlap(catalog,partition['members']):
        raise ValueError('ADQA split coverage or encoded-audio overlap audit differs')
    if config is not None:
        if (config.get('adqa_partition_sha256')!=partition['seal_sha256']
                or config.get('metadata_sha256')!=partition['source_metadata']['sha256']
                or any(config.get(k)!=v for k,v in asset_fields(partition).items())):
            raise ValueError('saved ADQA split does not match run-config identity')
        bind_checkpoint(config['s2_restore'],partition)


def install(directory,partition):
    path=directory/ARTIFACT
    if path.exists():
        if loads(path.read_text(encoding='utf-8'))!=partition:raise ValueError('existing ADQA partition changed; refusing overwrite')
    else:common.write_json(path,partition)


def read(directory,catalog,config):
    value=loads((directory/ARTIFACT).read_text(encoding='utf-8'))
    validate(value,catalog,config)
    return value


def aggregate(partition,catalog,predictions):
    validate(partition,catalog)
    if len(predictions)!=ADQA_ROWS:raise ValueError('complete original ADQA decisions required')
    groups={name:dict(correct=0,total=0,invalid=0,empty=0) for name in (SELECTED,NONSELECTED,'full_3000_reference')}
    for i,(p,member) in enumerate(zip(predictions,partition['members'])):
        if p.get('row_index')!=i or p.get('id')!=member['id'] or type(p.get('correct')) is not bool:
            raise ValueError('ADQA original v3 prediction ID/order/correct decision differs')
        for name in (member['split'],'full_3000_reference'):
            g=groups[name];g['total']+=1;g['correct']+=int(p['correct'])
            g['invalid']+=int(p['parsed']['status']!='RESOLVED');g['empty']+=int(p['parsed'].get('reason')=='empty')
    for g in groups.values():g['accuracy_percent']=100*g['correct']/g['total']
    if (groups[SELECTED]['total'],groups[NONSELECTED]['total'],groups['full_3000_reference']['total'])!=(COUNT,ADQA_ROWS-COUNT,ADQA_ROWS):
        raise ValueError('ADQA split denominators differ')
    return dict(status='PASS',version=VERSION,partition_sha256=partition['seal_sha256'],primary_scope=NONSELECTED,
        full_set_contains_training_rows=True,parsing='unchanged_original_ADQA_v3_per_question_decisions',
        groups=groups,audio_overlap=partition['audio_overlap'],
        limitations=['nonselected_questions_not_automatically_audio_disjoint','compare_checkpoints_on_the_same_question_subset'])
