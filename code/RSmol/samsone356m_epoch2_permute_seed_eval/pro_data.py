"""Read the sealed4592 MCQs, bind encoded audio and retain ordered native clips."""
from contextlib import contextmanager
from pathlib import Path
from mmau_pro_mcq_prepare import manifest as prepared
from samsone_stage1 import common
from . import registry, pro_scoring as scoring


class AdmissionError(ValueError):
    def __init__(self, phase, errors):
        self.phase, self.errors = phase, errors
        super().__init__(f'{phase}: {errors[:10]!r}')


def source_zip(a):
    return a.audio_zip or (a.dataset_dir/'data.zip' if (a.dataset_dir/'data.zip').is_file() else None)


def assets(a):
    return dict(manifest_sha256=common.file_sha(a.manifest_dir/'manifest.json'),
        manifest_jsonl_sha256=common.file_sha(a.manifest_dir/'manifest.jsonl'),
        source_parquet_sha256=common.file_sha(a.parquet), scorer_sha256=common.file_sha(a.evaluation_script),
        scoring_policy=scoring.POLICY, manifest_seal_sha256=registry.EXPECTED_SEAL)


def audio_identity(root, entry):
    """Stream content SHA and inspect the header, without decoding all waveforms."""
    import soundfile as sf
    root = root.resolve(strict=True)
    path = root/prepared.relative_path(entry['relative_path'])
    before = path.stat()
    metadata = prepared.audio_stat(root, entry['relative_path'])
    if metadata['bytes'] != entry['bytes']:
        raise ValueError('audio size differs from sealed manifest: '+entry['relative_path'])
    digest = common.file_sha(path)
    info = sf.info(str(path))
    if info.samplerate <= 0 or info.channels <= 0 or info.frames <= 0:
        raise ValueError('invalid audio header: '+entry['relative_path'])
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('audio changed during admission: '+entry['relative_path'])
    return dict(relative_path=entry['relative_path'], bytes=metadata['bytes'], sha256=digest,
        source_rate=info.samplerate, channels=info.channels, frames=info.frames,
        seconds=info.frames/info.samplerate, subtype=info.subtype, format=info.format,
        cropped_to_first30s=info.frames > 30*info.samplerate)


def prepare(a):
    validation = prepared.verify(a.parquet, a.audio_root, a.manifest_dir, source_zip(a))
    sealed = prepared.loads((a.manifest_dir/'manifest.json').read_text(encoding='utf-8'))
    s = sealed['statistics']
    if (validation['manifest_seal_sha256'] != registry.EXPECTED_SEAL
            or validation['rows'] != registry.ROWS[a.benchmark]
            or s['source_rows'] != registry.SOURCE_ROWS or s['excluded_rows'] != registry.EXCLUDED_ROWS
            or s['unique_audio_files'] != registry.UNIQUE_AUDIO or s['invalid_rows'] != 0):
        raise ValueError('expected user-verified MMAU-Pro sealed4592/5305/713/5039 release')
    scorer = scoring.verify_reference(a.evaluation_script)
    source_assets = assets(a)
    inventory = prepared.read_jsonl(a.manifest_dir/'audio_inventory.jsonl')
    audio, errors = {}, []
    for index, entry in enumerate(inventory):
        try:
            audio[entry['relative_path']] = audio_identity(a.audio_root, entry)
        except Exception as exc:
            errors.append(dict(relative_path=entry['relative_path'], error=str(exc)))
        if (index+1) % 500 == 0:
            print(f'[MMAU-Pro audio admission] {index+1}/{len(inventory)} errors={len(errors)}', flush=True)
    if errors:
        raise AdmissionError('audio_content_header', errors)
    records = prepared.read_jsonl(a.manifest_dir/'manifest.jsonl')
    catalog = []
    for row in records:
        paths = row['audio_paths']
        if not 1 <= len(paths) <= 3 or row['row_index'] != len(catalog):
            raise ValueError('ordered1..3 clips and contiguous source MCQs required')
        catalog.append(dict(row_index=row['row_index'], source_row_index=row['source_row_index'], id=row['id'],
            category=row['category'], question=row['question'], choices=row['choices'], answer=row['answer'],
            prompt=row['model_input']['prompt'], audio_paths=paths, audio=[audio[p] for p in paths],
            original_record=row['original_record'], manifest_record_sha256=row['record_sha256']))
    if assets(a) != source_assets:
        raise ValueError('input metadata/scorer changed during admission')
    audit = dict(status='PASS', rows=len(catalog), manifest=validation, statistics=s,
        catalog_sha256=common.sha(catalog), assets=source_assets, assets_sha256=common.sha(source_assets),
        scorer=scorer, audio_content_sha256=common.sha(list(audio.values())),
        audio_header_audit=dict(unique_files=len(audio), cropped_files=sum(x['cropped_to_first30s'] for x in audio.values()),
            multichannel_files=sum(x['channels'] > 1 for x in audio.values())), waveform_decode='on_demand_in_worker')
    return records, audit, catalog


def validate_audio(a, sample):
    for entry in sample['audio']:
        if audio_identity(a.audio_root, entry) != entry:
            raise ValueError('audio content/header differs from admitted catalog: '+entry['relative_path'])


@contextmanager
def paths(a, sample):
    validate_audio(a, sample)
    yield [a.audio_root/path for path in sample['audio_paths']]
    # Detect changes while the native decoder was consuming the files.
    validate_audio(a, sample)


def score(a, records, catalog, rows):
    return scoring.run(a.output_dir, catalog, rows)
