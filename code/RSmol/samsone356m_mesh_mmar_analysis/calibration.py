"""Question-equal per-region cross-fit means, excluding all target audio groups."""
import numpy as np
from . import config, storage


def build(directory,catalog,descriptions,observations):
    sums = np.zeros((5,6,len(config.REGIONS)+1,5),dtype=np.float64)
    counts = np.zeros((5,len(config.REGIONS)+1),dtype=np.int64)
    if len(observations) != len(catalog):
        raise ValueError('complete natural observations required before cross-fitting')
    for sample,description,row in zip(catalog,descriptions,observations):
        w = storage.load_arrays(directory,row['trace_artifact'])['router_probabilities'].astype(np.float64)
        regions = np.asarray(description['regions']); fold = sample['fold']
        if w.shape != (6,len(regions),5) or not np.isfinite(w).all():
            raise ValueError('router trace inventory differs')
        for region_index,region in enumerate((*config.REGIONS,'all')):
            mask = np.ones(len(regions),dtype=bool) if region == 'all' else regions == region
            if mask.any():
                sums[fold,:,region_index] += w[:,mask].mean(1)
                counts[fold,region_index] += 1
    tables, fallback = [], []
    for fold in range(5):
        donor_sums = sums.sum(0)-sums[fold]
        donor_counts = counts.sum(0)-counts[fold]
        if donor_counts[-1] == 0:
            raise ValueError('cross-fit fold has no other-audio donors')
        table = np.empty((6,len(config.REGIONS),5),dtype=np.float64)
        for j,region in enumerate(config.REGIONS):
            index = j if donor_counts[j] else len(config.REGIONS)
            if index != j:
                fallback.append(dict(fold=fold,region=region,fallback='other_audio_all_region_question_equal'))
            table[:,j] = donor_sums[:,index]/donor_counts[index]
        table /= table.sum(-1,keepdims=True)
        tables.append(table.astype(np.float32).tolist())
    for left in catalog:
        if any(right['fold'] != left['fold'] for right in catalog if right['audio_relative'] == left['audio_relative']):
            raise ValueError('same audio leaked across calibration folds')
    return dict(policy='five_audio_group_folds_question_equal_stage_region_mean_v1',
        gold_used=False, target_fold_excluded=True, table_router_order=config.ROUTERS,
        region_order=config.REGIONS, profiles=tables, region_question_counts_by_fold=counts.tolist(),
        fallback=fallback, catalog_sha256=config.sha(catalog), prompts_sha256=config.sha(descriptions),
        observations_sha256=config.sha([q['record_sha256'] for q in observations]))
