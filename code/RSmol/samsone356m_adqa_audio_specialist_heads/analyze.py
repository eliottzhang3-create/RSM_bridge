"""Recompute all statistics from durable observations; never import Torch/read audio/weights."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from samsone_stage1 import common
from . import arguments, config, storage, prepare


def correlation(x, y, weights=None, squared=None):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    total = w.sum()
    if total <= 0:
        return np.full(x.shape[1], np.nan)
    mean = w@x/total; ym = w@y/total
    # Centered variance for the original fit avoids cancellation in nearly constant heads.
    if weights is None:
        centered = x-mean
        var = (centered*centered).mean(0)
        cov = (y-ym)@centered/total
    else:
        var = np.maximum(w@(x*x if squared is None else squared)/total-mean*mean, 0)
        cov = (w*(y-ym))@x/total
    yvar = w@((y-ym)**2)/total
    result = np.full(x.shape[1], np.nan)
    # Identical floating-point inputs can leave a tiny residual after subtracting
    # their rounded mean. Detect constants explicitly, without a variance cutoff.
    spread = np.ptp(x[w > 0], axis=0) > 0
    valid = spread & (var > 0) & (yvar > 0) & np.isfinite(var)
    result[valid] = np.clip(cov[valid]/np.sqrt(var[valid]*yvar), -1, 1)
    return result


def top(rho, k):
    valid = np.flatnonzero(np.isfinite(rho))
    if len(valid) < k:
        return None
    return valid[np.lexsort((valid, -np.abs(rho[valid])))[:k]]


def listening(x, rho, heads):
    if heads is None or np.abs(rho[heads]).sum() == 0:
        return None
    return x[:, heads]@rho[heads]/np.abs(rho[heads]).sum()


def auc(y, scores):
    if scores is None:
        return None
    y = np.asarray(y); scores = np.asarray(scores)
    n1 = int(y.sum()); n0 = len(y)-n1
    if not n0 or not n1 or not np.isfinite(scores).all():
        return None
    order = np.argsort(scores, kind='stable'); sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1])+1]
    ends = np.r_[starts[1:], len(y)]
    ranks = np.empty(len(y), dtype=np.float64)
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start+1+end)/2
    return float((ranks[y == 1].sum()-n1*(n1+1)/2)/(n1*n0))


def groups(records):
    result = defaultdict(list)
    for i, r in enumerate(records):
        result[r['audio']['path']].append(i)
    return [np.asarray(v, dtype=np.int64) for v in result.values()]


def sample_indices(rng, clusters):
    return np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])


def interval(values):
    clean = [v for v in values if v is not None and np.isfinite(v)]
    return dict(valid_repeats=len(clean), ci95=np.quantile(clean, [.025, .975]).tolist() if clean else None)


def describe(y, score, changed):
    return dict(rows=len(y), correct=int(y.sum()), accuracy=float(y.mean()) if len(y) else None,
                auc=auc(y, score), changed=int(changed.sum()), unchanged=int((~changed).sum()),
                changed_score_mean=float(score[changed].mean()) if score is not None and changed.any() else None,
                unchanged_score_mean=float(score[~changed].mean()) if score is not None and (~changed).any() else None)


def metadata_diagnostics(records, y, score, changed):
    """Only labels explicitly present in metadata; never infer domains from question text."""
    result = {}
    for field in ('category', 'source'):
        labels = [r.get('original_record', {}).get(field) for r in records]
        names = sorted({v for v in labels if isinstance(v, str) and v.strip()})
        if not names:
            continue
        known = sum(isinstance(v, str) and bool(v.strip()) for v in labels)
        entry = dict(rows_with_label=known, rows_without_label=len(records)-known,
                     unique_labels=len(names), origin='original_metadata_'+field)
        if len(names) > 100:
            entry['status'] = 'OMITTED_HIGH_CARDINALITY_METADATA'
        else:
            entry.update(status='REPORTED', groups={})
            for name in names:
                flag = np.asarray([v == name for v in labels], dtype=bool)
                entry['groups'][name] = describe(y[flag], score[flag] if score is not None else None, changed[flag])
        result[field] = entry
    return result


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def statistics(records, observations, ks, primary, boot=2000, random_repeats=1000):
    matrix = np.asarray([v['audio']['audio_mass'] for v in observations], dtype=np.float64).reshape(len(records), -1)
    y = np.asarray([v['audio']['correct'] for v in observations], dtype=np.int64)
    silent_y = np.asarray([v['silence']['correct'] for v in observations], dtype=np.int64)
    changed = np.asarray([v['audio']['prediction'] != v['silence']['prediction'] for v in observations])
    cal = np.asarray([r['split'] == 'calibration' for r in records]); ev = ~cal
    xcal, xe, yc, ye = matrix[cal], matrix[ev], y[cal], y[ev]
    rho = correlation(xcal, yc)
    cal_records = [r for r in records if r['split'] == 'calibration']
    eval_records = [r for r in records if r['split'] == 'evaluation']
    cg, eg = groups(cal_records), groups(eval_records)
    selected = {k: top(rho, k) for k in ks}
    eval_scores = {k: listening(xe, rho, selected[k]) for k in ks}
    counts = {k: np.zeros(480, dtype=np.int64) for k in ks}
    layer_samples = {k: [] for k in ks}; jaccard = {k: [] for k in ks}
    valid_boot = {k: 0 for k in ks}
    rng = np.random.default_rng(config.SEED+1)
    # Center once before weighted moments, improving bootstrap conditioning.
    centered_cal = xcal-xcal.mean(0); squared = centered_cal*centered_cal
    for unused in range(boot):
        idx = sample_indices(rng, cg)
        w = np.bincount(idx, minlength=len(xcal))
        rb = correlation(centered_cal, yc, w, squared)
        for k in ks:
            chosen = top(rb, k)
            if chosen is None:
                continue
            valid_boot[k] += 1; counts[k][chosen] += 1
            layer_samples[k].append(np.bincount(chosen//15, minlength=32))
            if selected[k] is not None:
                overlap = len(set(chosen) & set(selected[k]))
                jaccard[k].append(overlap/(2*k-overlap))
    auc_samples = {k: [] for k in ks}; change_samples = {k: [] for k in ks}
    rng = np.random.default_rng(config.SEED+2)
    for unused in range(boot):
        idx = sample_indices(rng, eg)
        flag = changed[ev][idx]
        for k in ks:
            s = eval_scores[k]
            auc_samples[k].append(auc(ye[idx], s[idx] if s is not None else None))
            change_samples[k].append(float(s[idx][flag].mean()-s[idx][~flag].mean())
                                     if s is not None and flag.any() and (~flag).any() else None)
    null_auc = {k: [] for k in ks}; null_layers = {k: [] for k in ks}
    valid_heads = np.flatnonzero(np.isfinite(rho))
    rng = np.random.default_rng(config.SEED+3)
    for k in ks:
        if len(valid_heads) < k:
            continue
        for unused in range(random_repeats):
            chosen = rng.choice(valid_heads, size=k, replace=False)
            score = listening(xe, rho, chosen)
            null_auc[k].append(auc(ye, score))
            null_layers[k].append(np.bincount(chosen//15, minlength=32))
    all_valid = top(rho, int(np.isfinite(rho).sum()))
    ranks = {int(h): i+1 for i, h in enumerate(all_valid)}
    head_rows = []
    for h in range(480):
        row = dict(layer_index=h//15, layer=h//15+1, head_index=h % 15,
                   rho=float(rho[h]) if np.isfinite(rho[h]) else None,
                   abs_rho=float(abs(rho[h])) if np.isfinite(rho[h]) else None,
                   rank=ranks.get(h), mean_audio_mass=float(xcal[:, h].mean()),
                   validity='VALID' if np.isfinite(rho[h]) else 'UNDEFINED_CONSTANT_HEAD_OR_LABEL')
        for k in ks:
            row[f'top{k}'] = selected[k] is not None and h in selected[k]
            row[f'bootstrap_frequency_k{k}'] = float(counts[k][h]/valid_boot[k]) if valid_boot[k] else None
        head_rows.append(row)
    layer_rows, top_sets, validation = [], {}, {}
    for k in ks:
        chosen = selected[k]; score = eval_scores[k]
        top_sets[str(k)] = dict(status='AVAILABLE' if chosen is not None else 'UNAVAILABLE',
                               heads=[] if chosen is None else [dict(layer_index=int(h//15), layer=int(h//15+1),
                                                                    head_index=int(h % 15), rho=float(rho[h])) for h in chosen])
        for layer in range(32):
            heads = np.asarray([h for h in ([] if chosen is None else chosen) if h//15 == layer], dtype=np.int64)
            bs = np.asarray(layer_samples[k])
            ns = np.asarray(null_layers[k])
            layer_rows.append(dict(k=k, layer_index=layer, layer=layer+1, count=len(heads),
                within_layer_fraction=len(heads)/15, selected_fraction=len(heads)/k,
                positive=int((rho[heads] > 0).sum()), negative=int((rho[heads] < 0).sum()),
                sum_abs_rho=float(np.abs(rho[heads]).sum()),
                bootstrap_layer_present_frequency=float((bs[:, layer] > 0).mean()) if len(bs) else None,
                count_ci_low=float(np.quantile(bs[:, layer], .025)) if len(bs) else None,
                count_ci_high=float(np.quantile(bs[:, layer], .975)) if len(bs) else None,
                random_count_mean=float(ns[:, layer].mean()) if len(ns) else None))
        observed = auc(ye, score)
        null = [v for v in null_auc[k] if v is not None]
        changed_mean = float(score[changed[ev]].mean()) if score is not None and changed[ev].any() else None
        same_mean = float(score[~changed[ev]].mean()) if score is not None and (~changed[ev]).any() else None
        positive_change = changed_mean is not None and same_mean is not None and changed_mean > same_mean
        better_random = observed is not None and bool(null) and observed > float(np.quantile(null, .95))
        diagnostics = {}
        for stratum in config.STRATA:
            flag = np.asarray([r['group'] == stratum for r in eval_records])
            diagnostics[stratum] = describe(ye[flag], score[flag] if score is not None else None, changed[ev][flag])
        lengths = np.asarray([len(r['prompt_ids']) for r in eval_records])
        # Length strata are defined from calibration input lengths, never holdout outcomes.
        edges = np.quantile([len(r['prompt_ids']) for r in cal_records], [.25, .5, .75])
        bins = np.searchsorted(edges, lengths, side='right')
        length_diagnostics = {str(i): describe(ye[bins == i], score[bins == i] if score is not None else None,
                                              changed[ev][bins == i]) for i in range(4)}
        validation[str(k)] = dict(**describe(ye, score, changed[ev]), auc_bootstrap=interval(auc_samples[k]),
            random_auc_mean=float(np.mean(null)) if null else None,
            random_auc_ci95=np.quantile(null, [.025, .975]).tolist() if null else None,
            random_auc_p95=float(np.quantile(null, .95)) if null else None,
            random_tail_fraction=float((1+sum(v >= observed for v in null))/(len(null)+1)) if observed is not None and null else None,
            random_valid_repeats=len(null),
            changed_minus_unchanged=changed_mean-same_mean if changed_mean is not None and same_mean is not None else None,
            changed_difference_bootstrap=interval(change_samples[k]),
            calibration_bootstrap_valid_repeats=valid_boot[k], calibration_bootstrap_requested=boot,
            topk_jaccard_mean=float(np.mean(jaccard[k])) if jaccard[k] else None,
            choice_count_groups=diagnostics,
            original_metadata_groups=metadata_diagnostics(eval_records, ye, score, changed[ev]),
            length_quartile_edges_from_calibration=edges.tolist(), length_quartiles=length_diagnostics,
            exceeds_random_p95=bool(better_random), changed_group_score_higher=bool(positive_change),
            scientific_status='SUPPORTED_ON_HOLDOUT' if better_random and positive_change else 'NOT_ESTABLISHED')
    layer_rows.sort(key=lambda r: (r['k'], -r['count'], -r['sum_abs_rho'], r['layer']))
    per_item = []
    scores_all = {k: listening(matrix, rho, selected[k]) for k in ks}
    for i, r in enumerate(records):
        row = dict(index=i, id=r['id'], split=r['split'], choice_count=r['choice_count'], slot_count=r['slot_count'],
                   prompt_tokens=len(r['prompt_ids']), gold_index=r['gold_index'],
                   audio_prediction=observations[i]['audio']['prediction'], silence_prediction=observations[i]['silence']['prediction'],
                   audio_correct=int(y[i]), silence_correct=int(silent_y[i]), prediction_changed=bool(changed[i]))
        row.update({f'listening_k{k}': float(scores_all[k][i]) if scores_all[k] is not None else None for k in ks})
        per_item.append(row)
    summary = dict(status='ANALYSIS_COMPLETE', scientific_status=validation[str(primary)]['scientific_status'],
                   primary_k=primary, ks=ks, rows=len(records), calibration_rows=int(cal.sum()), evaluation_rows=int(ev.sum()),
                   calibration_correct=int(yc.sum()), valid_heads=int(np.isfinite(rho).sum()),
                   full_filtered_label_accuracy=float(y.mean()), evaluation_silence_label_accuracy=float(silent_y[ev].mean()),
                   bootstrap_unit='resolved_dataset_relative_audio_path_clusters',
                   choice_count_definition='nonempty_original_slots',
                   selection_uses='calibration_original_audio_only', validation=validation,
                   interpretation='Association/localization, not causal layer importance. Random tail fraction is not a permutation p-value.')
    return dict(summary=summary, head_rows=head_rows, layer_rows=layer_rows,
                topk=top_sets, per_item=per_item, rho=rho, bootstrap_counts=layer_samples,
                random_auc=null_auc)


def run(a):
    with storage.lock(a.output_dir):
        binding = storage.read(a.output_dir/'run_config.json')
        manifest = prepare.verify(storage.read(a.output_dir/'input_manifest.json'))
        if binding['manifest_sha256'] != manifest['sha256']:
            raise ValueError('run/manifest identity differs')
        journal = storage.Journal(a.output_dir, manifest, binding)
        if len(journal.rows) != len(manifest['records']):
            raise ValueError('analysis requires complete observations; resume extraction first')
        settings = dict(ks=a.ks, primary_k=a.primary_k, bootstrap_repeats=a.bootstrap_repeats,
                        random_repeats=a.random_repeats, seed=config.SEED,
                        analysis_source=common.sha(Path(__file__).read_text(encoding='utf-8')),
                        plot_source=common.sha((config.PACKAGE/'plot.py').read_text(encoding='utf-8')))
        destination = a.output_dir/'analysis'/common.sha(settings)[:12]
        destination.mkdir(parents=True, exist_ok=True)
        storage.freeze(destination/'analysis_config.json', settings)
        result = statistics(manifest['records'], journal.rows, a.ks, a.primary_k,
                            a.bootstrap_repeats, a.random_repeats)
        write_csv(destination/'head_scores.csv', result['head_rows'])
        write_csv(destination/'layer_ranking.csv', [r for r in result['layer_rows'] if r['k'] == a.primary_k])
        write_csv(destination/'layer_ranking_all_k.csv', result['layer_rows'])
        write_csv(destination/'per_item_scores.csv', result['per_item'])
        common.write_json(destination/'topk_heads.json', result['topk'])
        common.write_json(destination/'random_auc.json', result['random_auc'])
        common.write_json(destination/'bootstrap_layer_counts.json',
                          {str(k): [v.tolist() for v in values] for k, values in result['bootstrap_counts'].items()})
        from .plot import draw
        draw(destination, result, a.ks)
        summary = dict(result['summary'], analysis_dir=str(destination),
                       run_sha256=common.sha(binding), manifest_sha256=manifest['sha256'],
                       audio_content_identity_scope='resolved_dataset_relative_paths_no_audio_content_hash',
                       raw_observations_sha256=common.file_sha(a.output_dir/'observations.jsonl'))
        common.write_json(destination/'summary.json', summary)
        common.write_json(a.output_dir/'analysis_report.json', summary)
    return summary


def main(argv=None):
    result = run(arguments.parse(argv))
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
