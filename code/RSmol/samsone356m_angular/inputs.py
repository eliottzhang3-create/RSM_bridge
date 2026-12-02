"""Copy the existing FULL native cohort verbatim; no selected-subset filtering."""
import copy
from collections import Counter
from samsone_stage1 import common
from types import SimpleNamespace
from . import native_inputs, native_config
from . import config, storage


def validate(value):
    storage.verify_seal(value, 'manifest_sha256')
    task = value['task']; records = value['records']
    if (value['schema'] != config.SCHEMA or value['protocol'] != config.protocol(task)
            or len(records) != config.rows(task)
            or [r['index'] for r in records] != list(range(len(records)))
            or len({r['key'] for r in records}) != len(records)
            or value['record_inventory_sha256'] != storage.object_sha(records)):
        raise ValueError('angular manifest schema/protocol/full coverage/order differs')
    counts = Counter(r['group'] for r in records)
    if task == 'mmau' and counts != Counter(native_config.GROUPS['mmau']):
        raise ValueError('MMAU original three-group counts differ')
    if task == 'reasonaqa' and not set(counts) <= set(native_config.REASON_GROUPS):
        raise ValueError('unknown ReasonAQA source')
    for r in records:
        n = len(r['choice_bodies']); valid = r['choice_valid_mask']; gold = r['gold_index']
        if (r['dataset'] != task or not r['prompt_ids'] or 0 in r['prompt_original_ids']
                or len(r['prompt_ids']) != len(r['prompt_original_ids'])
                or not r['prompt_normalized'].endswith(' answer: ')
                or '<|endoftext|>' in r['prompt_normalized']
                or len(r['candidate_token_ids']) != n or len(r['candidate_labels']) != n
                or len(set(r['candidate_token_ids'])) != n or len(valid) != n or sum(valid) < 2
                or any(type(v) is not bool for v in valid)
                or any(type(i) is not int or not 0 <= i < 34111 for i in r['prompt_ids']+r['candidate_token_ids'])
                or gold is not None and (type(gold) is not int or not 0 <= gold < n or not valid[gold])
                or not r['audio_source_sha256']):
            raise ValueError(f'invalid original native prompt/target/audio record: {r["index"]}')
    return value


def verify_tokens(records, source):
    common.offline(); common.vendor()
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    from samsone_stage1.runtime import tokenizer_contract
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    audit = tokenizer_contract(tokenizer)
    mapping = {int(v): int(k) for k, v in storage.read_json(common.PACKAGE/'prune_map.json').items()}
    for r in records:
        normalized = Samsone356M._normalise_prompt(r['base_prompt'])+' answer: '
        ids = tokenizer.encode(normalized, add_special_tokens=True)
        if (normalized != r['prompt_normalized'] or ids != r['prompt_original_ids']
                or [mapping[i] for i in ids] != r['prompt_ids']
                or native_inputs.targets(tokenizer, mapping, r['candidate_labels']) != r['candidate_token_ids']):
            raise ValueError(f'existing native tokenizer/prompt mismatch at {r["index"]}')
    return audit


def ensure(a):
    from .model import validate_assets
    validate_assets(a)
    if not a.source_manifest.is_file():
        if a.source_manifest != config.source(a.task).expanduser().resolve():
            raise FileNotFoundError(a.source_manifest)
        # CPU-only prepare of the SAME original5000 pool, never tracing selection.
        source_args = SimpleNamespace(**vars(a))
        source_args.method = 'tracing'
        source_args.source_manifest = native_config.source('tracing', a.task)
        source_args.manifest = a.source_manifest
        # Preserve the canonical tracing tokenizer_path so a future tracing
        # preparation can reuse this shared full-pool manifest unchanged.
        source_args.text_model_dir = str(config.ROOT/'samsone356m_tracing/assets/smollm2-360m')
        native_inputs.ensure(source_args)
    source = native_inputs.validate(storage.read_json(a.source_manifest))
    if source['task'] != a.task or len(source['records']) != config.rows(a.task):
        raise ValueError('source must be the original FULL native ReasonAQA5000 manifest')
    # Original tracing manifests include the full pool. selection.json is never read.
    records = copy.deepcopy(source['records'])
    value = storage.seal(dict(schema=config.SCHEMA, task=a.task, protocol=config.protocol(a.task),
        source_path=str(a.source_manifest), source_file_sha256=common.file_sha(a.source_manifest),
        source_manifest_sha256=source['manifest_sha256'], tokenizer=source['tokenizer'],
        records=records, record_inventory_sha256=storage.object_sha(records)), 'manifest_sha256')
    validate(value)
    token_audit = verify_tokens(records, a.text_model_dir)
    # Mount aliases may differ; the actual vocabulary, IDs and every prompt are verified.
    if ({k:v for k,v in token_audit.items() if k!='tokenizer_path'} !=
            {k:v for k,v in source['tokenizer'].items() if k!='tokenizer_path'}):
        raise ValueError('source native tokenizer vocabulary/IDs differ')
    with native_inputs.prepared(records):
        for r in records:
            if native_inputs.payload(r)[1] != r['audio_source_sha256']:
                raise ValueError(f'audio changed since existing native freeze: {r["index"]}')
    with storage.output_lock(a.manifest.parent):
        if a.manifest.exists():
            if validate(storage.read_json(a.manifest)) != value:
                raise ValueError('new manifest already belongs to a different source or protocol')
        else: storage.write_json(a.manifest, value)
    return value


def main(argv=None):
    from .arguments import parse
    import json
    a = parse(argv)
    if a.check_args:
        print(json.dumps(common.printable(a))); return 0
    value = ensure(a)
    print(json.dumps(dict(status='MANIFEST_READY', rows=len(value['records']), manifest=str(a.manifest),
                          manifest_sha256=value['manifest_sha256']))); return 0


if __name__ == '__main__': raise SystemExit(main())
