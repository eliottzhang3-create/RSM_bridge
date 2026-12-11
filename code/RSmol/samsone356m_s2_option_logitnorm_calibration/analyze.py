"""Recompute from saved FP32 logits using NumPy only; never load a model or audio."""
import csv
import json
import math
import os
from pathlib import Path
import numpy as np
from . import arguments, contract, inputs, io, statistics, storage


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    io.sync_directory(path.parent)


def collect(folder):
    manifest = inputs.verify(io.read(folder/'input_manifest.json'))
    binding = io.read(folder/'run_config.json')
    experiment = io.digest(binding)
    if binding['manifest_sha256'] != manifest['seal_sha256'] or binding['protocol'] != contract.protocol():
        raise ValueError('saved calibration protocol/input identity differs')
    journal = storage.Journal(folder, manifest['records'], experiment, repair=False)
    worker = io.read(folder/'worker_report.json')
    complete = io.read(folder/'raw_complete.json')
    expected = dict(rows=contract.SAMPLES, exits=3*contract.SAMPLES, experiment_sha256=experiment,
        questions_sha256=io.file_sha(journal.path), progress_sha256=io.file_sha(journal.progress),
        artifact_inventory_sha256=io.digest([r['artifact'] for r in journal.rows]))
    if (len(journal.rows) != contract.SAMPLES or worker.get('status') != 'PASS'
            or worker.get('state_unchanged') is not True or complete.get('status') != 'PASS'
            or any(worker.get(k) != v or complete.get(k) != v for k, v in expected.items())):
        raise ValueError('extraction is not complete/verified; do not analyze partial samples')
    return manifest, binding, journal.rows, worker


def analyze(folder):
    folder = Path(folder)
    if not (folder/'raw_complete.json').is_file():
        raise ValueError('complete extraction marker is required before CPU analysis')
    with io.lock(folder, '.analysis.lock'):
        manifest, binding, saved_rows, worker = collect(folder)
        records = manifest['records']
        raw = {t: [] for t in contract.EXITS}
        geometry_rows, logits, recompute_errors = [], [], {}
        scientific_status = worker['scientific_status']
        for r, saved in zip(records, saved_rows):
            z = storage.load_artifact(folder/saved['artifact']['path'], r, io.digest(binding))
            logits.append(z)
            metrics = [statistics.actual(z[t], r) for t in range(3)]
            for t, name in enumerate(contract.EXITS):
                current, previous = metrics[t], saved['exits'][name]
                if current['predicted_slot'] != previous['predicted_slot']:
                    scientific_status = 'REVIEW_REQUIRED'
                for key, value in current.items():
                    if isinstance(value, float) and isinstance(previous.get(key), (int, float)):
                        recompute_errors[key] = max(recompute_errors.get(key, 0.0), abs(value-previous[key]))
                raw[name].append(current)
                geometry_rows.append(dict(row_index=r['row_index'], sample_key=r['sample_key'],
                    source_row_index=r['source_row_index'], source_dataset=r['source_dataset'], exit=name,
                    option_count=r['option_count'], centered_norm=current['centered_norm'],
                    option_mean=current['option_mean'], correct=current['correct'],
                    nll_full=current['nll_full'], nll_conditional=current['nll_conditional'],
                    label_mass=current['label_mass'], log_label_mass=current['log_label_mass'],
                    entropy_normalized=current['entropy_normalized'],
                    below_norm_threshold=current['below_norm_threshold']))
        t1, candidates = statistics.candidate_radii([r['centered_norm'] for r in raw['T1']])
        candidate_summaries, candidate_rows, paired_rows = [], [], []
        for candidate in candidates:
            by_exit = {}
            for t, name in enumerate(contract.EXITS):
                transformed = []
                for i, (z, r) in enumerate(zip(logits, records)):
                    a = statistics.actual(statistics.reconstruct(z[t], r, candidate['radius']), r)
                    if a['predicted_slot'] != raw[name][i]['predicted_slot']:
                        # Positive scaling can expose an FP64 tie but must never be hidden.
                        scientific_status = 'REVIEW_REQUIRED'
                    transformed.append(a)
                    paired_rows.append(dict(row_index=r['row_index'], sample_key=r['sample_key'], exit=name,
                        candidate=candidate['name'], radius=candidate['radius'], tau=candidate['tau'],
                        nll_full=a['nll_full'], nll_conditional=a['nll_conditional'], label_mass=a['label_mass'],
                        entropy_normalized=a['entropy_normalized'], original_norm=raw[name][i]['centered_norm'],
                        below_norm_threshold=a['below_norm_threshold']))
                by_exit[name] = statistics.summarize(transformed)
                summary = by_exit[name]
                candidate_rows.append(dict(candidate=candidate['name'], radius=candidate['radius'], tau=candidate['tau'],
                    ratio_to_M=candidate['ratio_to_M'], within_user_bounds=candidate['within_user_bounds'],
                    within_recommended_band=candidate['within_recommended_band'], selected=False, exit=name,
                    nll_full_mean=summary['nll_full']['mean'], nll_conditional_mean=summary['nll_conditional']['mean'],
                    label_mass_mean=summary['label_mass']['mean'], label_mass_min=summary['label_mass']['min'],
                    label_mass_below_99pct=summary['label_mass_below_99pct'],
                    entropy_normalized_mean=summary['entropy_normalized']['mean']))
            weighted_letter = sum(weight*by_exit[name]['nll_full']['mean']
                                  for weight, name in zip(contract.LETTER_WEIGHTS, contract.EXITS))
            candidate_summaries.append(dict(candidate, exits=by_exit, weighted_letter_ce_mean=weighted_letter,
                text_ce='NOT_COMPUTED_PHASE1', total_future_training_loss='NOT_COMPUTED_PHASE1'))
        ratios = {}
        for left, right in (('T1', 'T2'), ('T2', 'T3')):
            values = [b['centered_norm']/a['centered_norm'] if a['centered_norm'] > contract.EPSILON else None
                      for a, b in zip(raw[left], raw[right])]
            ratios[right+'/'+left] = statistics.describe(values)
        groups = {}
        for field in ('source_dataset', 'option_count'):
            groups[field] = {}
            for group in sorted({str(r[field]) for r in records}):
                indices = [i for i, r in enumerate(records) if str(r[field]) == group]
                groups[field][group] = {name: statistics.summarize([raw[name][i] for i in indices]) for name in contract.EXITS}
        summary = dict(status='PASS', phase=1, stage='AWAITING_USER_RADIUS' if candidates else 'DEGENERATE_CALIBRATION',
            scientific_status=scientific_status, samples=contract.SAMPLES, exits=3*contract.SAMPLES,
            initialization='original_released_Samsone356M_plus_fresh_gate_W0_bminus2',
            checkpoint_sha256=binding['model']['checkpoint_sha256'], experiment_sha256=io.digest(binding),
            input_manifest_sha256=manifest['seal_sha256'], source_sha256=binding['source_sha256'],
            selected_radius=None, selected_tau=None, automatic_training=False,
            T1_centered_norm=t1, user_radius_bounds=[.9*t1['median'], 1.5*t1['median']],
            recommended_radius_band=[t1['median'], 1.2*t1['median']],
            raw_exits={name: statistics.summarize(rows) for name, rows in raw.items()},
            raw_radius_ratios=ratios, groups=groups, radius_candidates=candidate_summaries,
            sample_source_counts=manifest['sample_source_counts'], pool_source_counts=manifest['pool_source_counts'],
            metric_recompute_max_abs_diagnostics=recompute_errors,
            future_loss=contract.protocol()['future_loss'],
            limitations=['Calibration samples belong to the training pool, not heldout evaluation.',
                'Preserving option mean does not preserve numerical Label Mass; raw and reconstructed values are separate.',
                'Fixed radius removes direct radial benefit only above1e-4; no guarantee raw inter-pass radius ratios reach1.',
                'K2 centered direction is degenerate; current sealed S2 requires four nonempty slots.',
                'No radius is selected and no training job is launched.',
                'Phase1 collects first-letter logits only; future T3 text/EOS CE is not computed here.'])
        out = folder/'analysis'
        out.mkdir(exist_ok=True)
        io.write(out/'radius_report.json', summary)
        write_csv(out/'per_sample_raw.csv', geometry_rows)
        write_csv(out/'radius_candidates.csv', candidate_rows)
        write_csv(out/'per_sample_candidates.csv', paired_rows)
        lines = ['# Samsone356M option-subspace radius calibration', '',
            '**Phase1 only. Awaiting your R/tau; no training launched.**', '',
            f'- Fixed training sample: {contract.SAMPLES}; seed: {contract.SEED}.',
            '- Initialization: original released356M + fresh shared gate W=0, b=-2.',
            f'- T1 median M: {t1["median"]:.12g}', f'- T1 Q75: {t1["q75"]:.12g}',
            f'- User bounds [0.9M,1.5M]: {summary["user_radius_bounds"]}',
            f'- Recommended [M,1.2M]: {summary["recommended_radius_band"]}',
            f'- Scientific diagnostic status: {scientific_status}', '',
            '|Candidate|R|tau=1/R|Within bounds|Weighted letter CE|', '|---|---:|---:|---|---:|']
        for c in candidate_summaries:
            lines.append(f'|{c["name"]}|{c["radius"]:.9g}|{c["tau"]:.9g}|{c["within_user_bounds"]}|{c["weighted_letter_ce_mean"]:.9g}|')
        if not candidates:
            lines += ['', 'T1 median is <=1e-4. Calibration is degenerate; no candidate radius is fabricated.']
        lines += ['', 'See radius_report.json for distributions, both Label Mass values and subgroup counts.',
            'Candidate CE is an offline diagnostic, not a selected hyperparameter or a model evaluation score.',
            'Future loss: independent sample-mean weighted first-letter CE + beta1.0 T3 remaining-token mean CE.',
            'Return this report and the complete output folder; specify either positive R or tau for phase2.']
        temporary = out/'summary.md.tmp'
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            stream.write('\n'.join(lines)+'\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, out/'summary.md')
        return summary


def main(argv=None):
    a = arguments.parse(argv, 'analyze')
    summary = analyze(a.output_dir)
    print(json.dumps(dict(status=summary['status'], stage=summary['stage'],
        M=summary['T1_centered_norm']['median'], Q75=summary['T1_centered_norm']['q75'],
        selected_radius=None, selected_tau=None, report=str(a.output_dir/'analysis/radius_report.json'))), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
