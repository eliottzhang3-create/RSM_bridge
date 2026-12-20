"""Read-only admission of completed generation artifacts and sealed metadata."""
from collections import Counter
from . import common as io, config as c


def metadata(args):
    folder = args.prepared_dir
    files = {n: io.identity(folder/n) for n in ('manifest.json', 'inputs.jsonl', 'provenance/test-emo.json')}
    manifest = io.read(folder/'manifest.json')
    if (manifest.get('seal_sha256') != c.SEAL
            or io.sha({k: v for k, v in manifest.items() if k != 'seal_sha256'}) != c.SEAL
            or manifest.get('status') != 'AUDIO_READY' or manifest.get('rows') != c.ROWS
            or manifest.get('counts') != c.COUNTS
            or manifest['binding']['metadata_sha256'] != c.METADATA_SHA
            or files['provenance/test-emo.json']['sha256'] != c.METADATA_SHA
            or manifest['inputs_sha256'] != files['inputs.jsonl']['sha256']):
        raise ValueError('approved sealed test-emo metadata/input identity required')
    meta = io.read(folder/'provenance/test-emo.json')
    raw = (folder/'inputs.jsonl').read_bytes()
    if not raw.endswith(b'\n'):
        raise ValueError('prepared catalog has incomplete tail')
    inputs = [io.decode(line) for line in raw.splitlines()]
    if (len(meta) != c.ROWS or len(inputs) != c.ROWS or len({r['utt_id'] for r in meta}) != c.ROWS
            or dict(Counter(r['source'] for r in inputs)) != c.COUNTS):
        raise ValueError('requires all1289 unique original-order metadata rows and source counts')
    for i, (m, r) in enumerate(zip(meta, inputs)):
        if (r['row_index'] != i or r['utt_id'] != m['utt_id'] or r['metadata_record_sha256'] != io.sha(m)
                or not all(isinstance(m.get(k), str) for k in ('utt_id', 'transcript', 'info'))
                or r['transcript'] != m['transcript'] or r['info'] != m['info']):
            raise ValueError('prepared metadata mapping differs at row'+str(i))
    if files != {n: io.identity(folder/n) for n in files}:
        raise ValueError('metadata changed during admission')
    return meta, inputs, files


def generation(args, name, meta, inputs, prepared_files):
    # These two existing modules are pure standard library; never import model,
    # audio preparation, Torch, SoundFile, Transformers or checkpoint loaders.
    from samsone_speech_sdeval_generation import config as gen, storage as gen_storage
    folder = c.generation_dir(args, name)
    output = c.output_dir(args, name).resolve()
    for protected in [folder.resolve(), args.prepared_dir.resolve()]:
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError('judge output must be isolated from generation/prepared inputs')
    filenames = ('run_config.json', 'model_audit.json', 'progress.json', 'generation_report.json',
                 'raw_generations.jsonl', 'predictions_for_judge.json')
    files = {n: io.identity(folder/n) for n in filenames}
    config = io.read(folder/'run_config.json'); audit = io.read(folder/'model_audit.json')
    progress = io.read(folder/'progress.json'); report = io.read(folder/'generation_report.json')
    predictions = io.read(folder/'predictions_for_judge.json')
    spec = c.MODELS[name]; restored = audit.get('final_restore', {})
    dataset = config.get('dataset', {})
    checkpoint = config.get('checkpoint', {})
    if (config.get('format') != 1 or config.get('model') != name or config.get('protocol') != gen.PROTOCOL
            or dataset.get('manifest_seal_sha256') != c.SEAL or dataset.get('metadata_sha256') != c.METADATA_SHA
            or dataset.get('inputs_sha256') != prepared_files['inputs.jsonl']['sha256']
            or dataset.get('rows') != c.ROWS or dataset.get('counts') != c.COUNTS
            or not isinstance(config.get('source'), dict) or not config['source']
            or checkpoint.get('sha256') != audit.get('checkpoint_sha256')
            or checkpoint.get('bytes') != audit.get('checkpoint_bytes')
            or audit.get('base_checkpoint_sha256') != config.get('base_checkpoint_sha256')
            or audit.get('logical_layers') != (32 if name == 'cot' else 47)
            or audit.get('use_cache') is not False or audit.get('max_new_tokens') != 965
            or restored.get('status') != 'FINAL_MODEL_CONTRACT_PASS' or restored.get('schema_version') != spec['schema']
            or restored.get('route') != spec['route'] or restored.get('step') != 3879 or restored.get('cursor') != [3, 0]
            or restored.get('strict_load') is not True or restored.get('loaded_values_exact') is not True
            or restored.get('tied_weights') is not True or restored.get('named_inventory_verified') is not True
            or restored.get('stage1_checkpoint_loaded') is not False or restored.get('optimizer_created') is not False):
        raise ValueError('generation model/protocol/checkpoint restore identity differs: '+name)
    if (report.get('status') != 'GENERATION_PASS' or report.get('rows') != c.ROWS or report.get('skipped') != 0
            or report.get('counts') != c.COUNTS or report.get('binding_sha256') != io.sha(config)
            or report.get('model_checkpoint_sha256') != checkpoint['sha256']
            or report.get('predictions_sha256') != files['predictions_for_judge.json']['sha256']
            or report.get('raw_generations_sha256') != files['raw_generations.jsonl']['sha256']
            or progress.get('status') != 'GENERATION_PASS' or progress.get('completed') != c.ROWS
            or progress.get('total') != c.ROWS or not isinstance(predictions, dict)
            or set(predictions) != {m['utt_id'] for m in meta} or not all(isinstance(v, str) for v in predictions.values())):
        raise ValueError('complete PASS/hash/coverage report and predictions required: '+name)
    raw = (folder/'raw_generations.jsonl').read_bytes()
    if not raw.endswith(b'\n'):
        raise ValueError('generation journal has incomplete tail; judge never repairs it')
    values = [io.decode(line) for line in raw.splitlines()]
    if len(values) != c.ROWS:
        raise ValueError('generation journal must contain exactly1289 rows')
    rows = []
    fingerprints = []
    for i, (value, m, prepared) in enumerate(zip(values, meta, inputs)):
        if (set(value) != {'binding_sha256', 'row', 'checksum'} or value['binding_sha256'] != io.sha(config)
                or value['checksum'] != io.sha({k: v for k, v in value.items() if k != 'checksum'})):
            raise ValueError('generation journal checksum/identity differs at row'+str(i))
        row = value['row']; gen_storage.validate_row(row)
        if (row.get('row_index') != i or row.get('utt_id') != m['utt_id'] or row.get('source') != prepared['source']
                or row.get('prepared_audio') != prepared['prepared_audio'] or row['reply'] != predictions[m['utt_id']]):
            raise ValueError('generation ID/order/audio/parsed reply differs at row'+str(i))
        rows.append(dict(row_index=i, utt_id=m['utt_id'], source=prepared['source'], transcript=m['transcript'],
            info=m['info'], reply=row['reply'], answer_status=row['answer_status'],
            generation_stop=row['stop_reason'], full_format_valid=row['full_format_valid']))
        fingerprints.append(dict(utt_id=m['utt_id'], input_fingerprints=row['input_fingerprints']))
    raw_rows = [v['row'] for v in values]
    recomputed = dict(answer_status=dict(Counter(r['answer_status'] for r in raw_rows)),
        stop_reasons=dict(Counter(r['stop_reason'] for r in raw_rows)),
        full_format_valid=sum(r['full_format_valid'] for r in raw_rows),
        generated_tokens=sum(len(r['generated_token_ids']) for r in raw_rows))
    if any(report.get(k) != v for k, v in recomputed.items()):
        raise ValueError('generation report statistics differ from raw journal')
    if files != {n: io.identity(folder/n) for n in filenames}:
        raise ValueError('generation artifacts changed during admission')
    return dict(model=name, rows=rows, artifact_files=files, prepared_files=prepared_files,
        checkpoint=checkpoint, generation_binding_sha256=io.sha(config), generation_source_sha256=io.sha(config['source']),
        generation_protocol=gen.PROTOCOL, input_fingerprints_sha256=io.sha(fingerprints),
        empty_replies=sum(r['reply'] == '' for r in rows), generation_statistics=recomputed,
        metadata_origin_verified=False, sample_equivalence_to_original_release='NOT_PROVEN')


def prepare(args):
    meta, inputs, files = metadata(args)
    admissions = {name: generation(args, name, meta, inputs, files) for name in c.names(args)}
    if len(admissions) == 2:
        a, b = admissions.values()
        for key in ('prepared_files', 'generation_source_sha256', 'generation_protocol', 'input_fingerprints_sha256'):
            if a[key] != b[key]:
                raise ValueError('cross-model generation inputs/protocol/source differ: '+key)
    return admissions


def brief(value):
    return {k: value[k] for k in ('model', 'checkpoint', 'empty_replies', 'generation_statistics',
        'generation_binding_sha256', 'input_fingerprints_sha256')}


def unchanged(args, value):
    folder = c.generation_dir(args, value['model'])
    if (value['artifact_files'] != {n: io.identity(folder/n) for n in value['artifact_files']}
            or value['prepared_files'] != {n: io.identity(args.prepared_dir/n) for n in value['prepared_files']}):
        raise ValueError('generation/metadata inputs changed during judging')
