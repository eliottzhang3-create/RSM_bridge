"""Audit complete requested tasks and pack only compact scientific outputs; no model import."""
import argparse
import json
from pathlib import Path
import tarfile
from samsone_stage1 import common
from . import config, storage, binding_diagnostics


def _main(config, argv=None):
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('target', nargs='?', default='all', choices=('all', *config.MODELS, *[k for k in config.TASKS if k not in config.MODELS]))
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--diagnose', action='store_true', help='Read-only check of all task headers, counts, reports and saved hashes; no archive/no inference.')
    a = p.parse_args(argv)
    root = a.output_root.expanduser().absolute()
    tasks = [t for t, (m, _) in config.TASKS.items() if a.target in ('all', t, m)]
    if a.diagnose:
        summary = binding_diagnostics.diagnose(config, root, tasks)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return int(summary['status'] != 'HEADERS_PASS')
    inventory, reports = {}, {}
    shared, checkpoints, actual_audio = None, {}, {}
    for task in tasks:
        variant, _ = config.TASKS[task]
        directory = root/task/config.MODELS[variant]['run']/'step-4264'
        cfg, report, artifacts = storage.complete(config, directory, task)
        binding = cfg['bindings']
        inputs = tuple(binding[k] for k in ('catalog', 'prompts', 'audio_plan'))
        if shared is not None and shared != inputs:
            raise ValueError('cross-task benchmark/prompt/audio plan differs')
        shared = inputs
        if variant in checkpoints and checkpoints[variant] != binding['checkpoint']:
            raise ValueError('same model tasks used different final checkpoint')
        checkpoints[variant] = binding['checkpoint']
        # Encoder outputs must agree across models for the same actual source,
        # independently of their learned projector and native/CA decisions.
        with (directory/'questions.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                q = json.loads(line)
                meta = q['input_provenance']
                key = (q['row_index'], q['audio'])
                value = {k: meta[k] for k in ('encoded_sha256', 'valid_samples', 'processed_waveform', 'processed_mask', 'features', 'encoder_sha256')}
                if key in actual_audio and actual_audio[key] != value:
                    raise ValueError('cross-model actual audio frontend differs')
                actual_audio[key] = value
        for name in (*storage.FILES, *artifacts):
            path = directory/name
            inventory[path.relative_to(root).as_posix()] = dict(bytes=path.stat().st_size, sha256=common.file_sha(path))
        reports[task] = report
    manifest = dict(schema=1, status='PASS', experiment=config.NAME, tasks=tasks, protocol=config.protocol(), files=inventory,
        decisions=sum(r['decisions_completed'] for r in reports.values()),
        aliases_reused=sum(r['decisions_alias_reused'] for r in reports.values()),
        decisions_reused=sum(r.get('decisions_reused', 0) for r in reports.values()),
        audio_length_mismatch_rows=sum(len(r.get('audio_length_mismatches', [])) for r in reports.values()),
        numerical_review_required=any(r['numerical_review_required'] for r in reports.values()),
        weights_audio_frontend_cache_prefix_cache_full_hidden_included=False,
        router_probabilities_and_predefined_CA_heatmaps_included=True)
    path = root/('transfer_manifest_'+a.target+'.json')
    common.write_json(path, manifest)
    if a.verify_only:
        print(json.dumps(dict(status='VERIFIED', manifest=str(path))), flush=True)
        return 0
    archive = root/(config.NAME+'_'+a.target+'_results.tar.gz')
    temporary = archive.with_name(archive.name+'.tmp')
    with tarfile.open(temporary, 'w:gz') as tar:
        for name in sorted(inventory):
            tar.add(root/name, arcname=name, recursive=False)
        tar.add(path, arcname='transfer_manifest.json', recursive=False)
    temporary.replace(archive)
    print(json.dumps(dict(status='PACKED', archive=str(archive), bytes=archive.stat().st_size)), flush=True)
    return 0


def main(argv=None):
    return _main(config, argv)


if __name__ == "__main__":
    raise SystemExit(main())
