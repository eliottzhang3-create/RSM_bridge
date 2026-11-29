"""Stream encoded inputs in original order, preserving the validated prompt builder."""
from samsone_stage1 import common, dataset
from .arguments import ROWS


def official(args):
    mmau, mmar = dataset.helpers()
    if args.benchmark == 'mmau':
        records = mmau.load_official_records(args.metadata_json)
        audit = mmau.audit_mmau_v051525(args.metadata_json, args.evaluation_script, records)
    else:
        records = mmar.load_mmar_records(args.metadata_json)
        audit = mmar.audit_mmar_artifacts(args.metadata_json, args.audio_root, args.evaluation_script, records)
    if len(records) != ROWS or audit['status'] != 'PASS':
        raise ValueError(f'official {args.benchmark} artifact audit failed: {audit}')
    return records, audit


def describe(sample):
    return {key: value for key, value in sample.items() if key != 'audio'}


def iterate(args, records):
    mmau, mmar = dataset.helpers()
    seen = set()
    if args.benchmark == 'mmau':
        import pyarrow.parquet as pq
        if pq.ParquetFile(args.parquet).metadata.num_rows != ROWS:
            raise ValueError('MMAU requires exactly 1000 physical parquet rows')
        index = mmau.build_metadata_index(records)
        source = mmau.iter_parquet_rows(args.parquet, batch_size=1)
    else:
        source = enumerate(records)
    count = 0
    for row_index, row in source:
        if row_index != count:
            raise ValueError('benchmark row order is not contiguous')
        if args.benchmark == 'mmau':
            sample = mmau._prepare_metadata_row(
                row, metadata_index=index, dataset_dir=args.dataset_dir,
                audio_root=args.audio_root, prefer_official_audio_file=True,
                prompt_builder=mmau.build_fixed_order_prompt, audio_decoder=dataset.audio_source)
            sample['audio'] = sample.pop('waveform')
            sample.pop('audio2_reused', None)
            sample['row_index'] = row_index
        else:
            path = mmar.resolve_mmar_audio_path(args.audio_root, row['audio_path'])
            audio, info = dataset.audio_source(path, base_dir=args.audio_root)
            choices = list(row['choices'])
            sample = dict(id=str(row['id']), row_index=row_index, question=str(row['question']),
                          choices=choices, answer=str(row['answer']), official_record=row,
                          prompt=mmau.build_fixed_order_prompt(str(row['question']), choices),
                          audio=audio, **info)
        if not sample['id'] or sample['id'] in seen:
            raise ValueError(f'duplicate/empty benchmark ID at row {row_index}')
        seen.add(sample['id'])
        count += 1
        yield sample
    expected = {mmau._official_id(r) if args.benchmark == 'mmau' else str(r['id']) for r in records}
    if count != ROWS or seen != expected:
        raise ValueError('benchmark traversal does not cover all 1000 official IDs')


def prepare(args):
    records, audit = official(args)
    # Never retain every encoded clip in memory. The catalog contains only
    # metadata and actual audio content fingerprints.
    catalog = [describe(sample) for sample in iterate(args, records)]
    if len(catalog) != ROWS or [s['row_index'] for s in catalog] != list(range(ROWS)):
        raise ValueError('complete benchmark input catalog is required')
    return records, audit, catalog
