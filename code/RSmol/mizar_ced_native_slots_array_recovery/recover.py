"""Replay the unchanged native worker in isolation, then verify before restoring."""
import argparse
from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from mizar_ced_loop_exit_analysis import reports, storage
from mizar_ced_native_slots_analysis import artifacts, config, worker

PACKAGE = Path(__file__).resolve().parent
SCHEMA = 'mizar_ced_native_slots_exact_mesh_array_recovery_v1'


def parser():
    result = worker.parser()
    result.description = __doc__
    result.set_defaults(target='mesh')
    result.add_argument('--recovery-root', type=Path,
                        help='default: <output-root>/mesh_arrays_recovery_v1; must be inside output-root')
    return result


def locations(args):
    root = args.output_root.resolve()
    stage = (args.recovery_root or root/'mesh_arrays_recovery_v1').resolve()
    original = root/'mesh'
    if (args.target != 'mesh' or not stage.is_relative_to(root)
            or stage == root or any(stage.is_relative_to(root/name) for name in ('mesh', 'recursive', 'combined'))
            or any((root/name).is_relative_to(stage) for name in ('mesh', 'recursive', 'combined'))):
        raise ValueError('recovery is mesh only; use a separate recovery directory inside output-root')
    if original.is_symlink() or (root/'recursive').is_symlink() or (root/'combined').is_symlink():
        raise ValueError('result target/combined directories must not be symlinks')
    return root, original, stage


def recovery_sources():
    paths = list(PACKAGE.glob('*.py'))+list(PACKAGE.glob('*.sh'))+list(PACKAGE.glob('*.json'))+[
        config.ROOT/'run_mizar_ced_native_slots_recover_mesh_arrays_3090.sh']
    return {p.relative_to(config.ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in sorted(paths)}


def preflight(args):
    _root, original, _stage = locations(args)
    for name, expected in storage.read_json(PACKAGE/'parent_sources.json').items():
        path = config.ROOT/name
        if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
            raise ValueError('protected original analysis source changed: '+name)
    identity = storage.read_json(original/'run_config.json')
    report = storage.read_json(original/'analysis_report.json')
    if (identity.get('schema') != config.SCHEMA or identity.get('target') != 'mesh'
            or identity.get('protocol') != config.PROTOCOL or report.get('status') != 'PASS'
            or report.get('questions') != 2000):
        raise ValueError('requires the original completed PASS/2000 MeSH run and intact journal')
    spec = worker.preflight(args)
    if worker.source_identity(spec) != identity['sources']:
        raise ValueError('current native inference sources differ from original run; keep original code unchanged')
    if {k: str(v) if isinstance(v, Path) else v for k, v in spec.items()} != identity['binding']:
        raise ValueError('checkpoint/runtime/training binding differs from original run')
    for key in ('checkpoint', 'runtime_config'):
        storage.verify_file(identity[key])
    return identity


def preserved_files(root):
    """Only read existing reports/journals; neither worker writes into these."""
    return {p.relative_to(root).as_posix(): storage.file_sha(p)
        for target in ('mesh', 'recursive') for p in sorted((root/target).iterdir())
        if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv')}


def require_preserved(root, expected):
    if preserved_files(root) != expected:
        raise ValueError('original MeSH/recursive result files changed during recovery')


def validate_original_rows(original, identity):
    manifest = storage.read_json(original/'input_manifest.json')
    if (storage.digest(manifest['records']) != identity['dataset_sha256']
            or manifest['dataset_sha256'] != identity['dataset_sha256']
            or manifest['files'] != identity['input_files']):
        raise ValueError('original manifest differs from recorded run identity')
    rows = storage.journal(original/'questions.jsonl')
    for row in rows:
        worker.validate_row(row, 'mesh')
        if row['array_artifact']['relative_path'] != artifacts.filename(row):
            raise ValueError('original artifact path differs from native per-question contract')
    proxies = [{**r, 'schema': worker.parent_config.SCHEMA,
                'readouts': r['conditions']['clean']['readouts']} for r in rows]
    if len(reports.coverage(proxies, 'mesh', manifest)) != 2000:
        raise ValueError('original MeSH journal is not complete2000')
    selected = set(worker.trace_selection(manifest))
    if set(identity['trace_keys']) != selected or any(
            r['full_source_trace'] != (r['key'] in selected) for r in rows):
        raise ValueError('original full-source trace selection differs')
    return rows


def comparable(row):
    """Resume may add equivalence anchors; every scientific field stays exact."""
    result = copy.deepcopy(row)
    result.pop('record_sha256', None)
    silence_error = result.pop('silence_prefix_equivalence_max_abs', None)
    if silence_error not in (None, 0):
        raise ValueError('nonzero original/replayed native silence-prefix error')
    for condition in config.CONDITIONS:
        audit = result['conditions'][condition].pop('native_equivalence', None)
        if audit is not None and (audit.get('status') != 'PASS'
                or audit.get('observer_vs_unobserved_max_abs') != 0
                or audit.get('compared_vocabulary_logits') != 49152):
            raise ValueError('invalid original/replayed native equivalence anchor')
    return result


def check_reproduction(original_identity, original_rows, replay):
    if storage.read_json(replay/'run_config.json') != original_identity:
        raise ValueError('replayed checkpoint/data/source/environment identity differs; refusing restoration')
    report = storage.read_json(replay/'analysis_report.json')
    if report.get('status') != 'PASS' or report.get('questions') != 2000:
        raise ValueError('replayed worker has not completed PASS/2000')
    replay_rows = storage.journal(replay/'questions.jsonl')
    if len(replay_rows) != len(original_rows):
        raise ValueError('replayed journal coverage differs')
    for old, new in zip(original_rows, replay_rows):
        worker.validate_row(new, 'mesh')
        if comparable(old) != comparable(new):
            raise ValueError('exact replay differs at '+old['key']+'; original results were left intact')
        # This uses the OLD saved SHA/bytes/inventory, not newly declared hashes.
        artifacts.verify(replay, old, inspect=True)
    return report


def verify_arrays(directory, rows):
    for row in rows:
        artifacts.verify(directory, row, inspect=True)


def publish_arrays(root, original, replay):
    source, destination = replay/'arrays', original/'arrays'
    if (not source.resolve().is_relative_to(root.resolve())
            or not destination.resolve().is_relative_to(root.resolve())
            or source.is_symlink() or destination.exists() or destination.is_symlink()):
        raise ValueError('refusing unsafe source or any existing original arrays directory')
    # Same-filesystem atomic directory rename, protected by both target and
    # collect locks. Never move/delete any existing result or journal.
    source.rename(destination)


def run(args):
    root, original, stage = locations(args)
    started, claimed = time.monotonic(), False
    report = {'schema': SCHEMA, 'status': 'FAILED', 'target': 'mesh',
              'original_output': str(original), 'recovery_root': str(stage)}
    with ExitStack() as locks:
        locks.enter_context(storage.lock(root/'combined'))
        locks.enter_context(storage.lock(original))
        locks.enter_context(storage.lock(stage))
        try:
            identity = preflight(args)
            sources = recovery_sources()
            preserved = preserved_files(root)
            recovery_identity = {'schema': SCHEMA, 'original_run_config_sha256': storage.digest(identity),
                'preserved_results': preserved, 'recovery_sources': sources}
            storage.claim(stage, recovery_identity)
            claimed = True
            storage.write_json(stage/'recovery_report.json', {**report, 'status': 'RUNNING'})
            rows = validate_original_rows(original, identity)
            destination = original/'arrays'
            if destination.is_symlink():
                raise ValueError('refusing a symlink arrays directory')
            if destination.exists():
                # Supports interruption after the final rename, without ever
                # overwriting a pre-existing/partial/corrupt arrays directory.
                verify_arrays(original, rows)
                report['mode'] = 'ALREADY_RESTORED_EXACT'
            else:
                replay_root = stage/'recomputed'
                replay = replay_root/'mesh'
                native_args = argparse.Namespace(**vars(args))
                del native_args.recovery_root
                native_args.output_root, native_args.target = replay_root, 'mesh'
                native_args.check_args = False
                print(json.dumps({'event': 'MESH_ARRAY_RECOVERY_REPLAY', 'target': 'mesh',
                    'questions': 2000, 'replay_output': str(replay)}), flush=True)
                replay_report = worker.run(native_args)
                if replay_report.get('status') != 'PASS':
                    raise RuntimeError('isolated MeSH replay failed; see '+str(replay/'analysis_report.json'))
                checked = check_reproduction(identity, rows, replay)
                old_report = storage.read_json(original/'analysis_report.json')
                for name in ('parameter_buffer_sha256_before', 'parameter_buffer_sha256_after'):
                    if checked[name] != old_report[name]:
                        raise ValueError('replayed model parameter/buffer digest differs')
                require_preserved(root, preserved)
                if preflight(args) != identity or recovery_sources() != sources:
                    raise ValueError('inputs or recovery source changed before restoration')
                storage.write_json(stage/'recovery_report.json', {**report,
                    'status': 'VERIFIED_READY_TO_RESTORE', 'verified_questions': len(rows),
                    'all_original_npz_sha256_exact': True})
                publish_arrays(root, original, replay)
                verify_arrays(original, rows)
                report['mode'] = 'RESTORED_EXACT_ATOMIC_DIRECTORY_RENAME'
            require_preserved(root, preserved)
            if recovery_sources() != sources:
                raise ValueError('recovery source changed during execution')
            report.update(status='PASS', questions=len(rows), restored_arrays=len(rows),
                all_original_npz_sha256_exact=True, original_journals_reports_csv_unchanged=True,
                recursive_rerun=False, collect_ready=True)
        except Exception as exc:
            report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        finally:
            report['elapsed_seconds'] = time.monotonic()-started
            if claimed:
                storage.write_json(stage/'recovery_report.json', report)
    print(json.dumps({'event': 'MESH_ARRAY_RECOVERY_COMPLETE', **report}, ensure_ascii=False), flush=True)
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    if args.check_args:
        print(json.dumps({'target': args.target, 'output': str(args.output_root),
                          'recovery_root': str(locations(args)[2])}, indent=2))
        return 0
    return 0 if run(args)['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
