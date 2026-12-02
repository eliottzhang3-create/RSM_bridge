"""Explicit physical-layer mapping and diagnostic (never forced) ETD knees."""
from collections import Counter
import warnings
import numpy as np
from . import config
from .vendor.knee_locator import KneeLocator

BASE = dict(curve='convex', direction='decreasing', interp_method='polynomial',
            polynomial_degree=2, online=True, S=1.)


def locate(y, x=None, *, sensitivity=1., interpolation='polynomial'):
    y = np.asarray(y, dtype=np.float64)
    x = np.arange(1, len(y)+1, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    if y.ndim != 1 or x.shape != y.shape or not np.isfinite(y).all() or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError('finite increasing coordinates and finite distances required')
    result = dict(status='NO_KNEE', knee=None, all_knees=[], x=x.tolist(), raw=y.tolist(),
                  parameters={**BASE, 'S':sensitivity, 'interp_method':interpolation})
    if len(y) < 4: return dict(result, reason='fewer_than_four_points')
    if np.ptp(y) <= 1e-12: return dict(result, reason='flat_curve')
    fitted = np.polyval(np.polyfit(x, y, 2), x) if interpolation == 'polynomial' else y.copy()
    if np.ptp(fitted) <= 1e-12: return dict(result, reason='flat_fitted_curve')
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        k = KneeLocator(x, y, **{**BASE, 'S':sensitivity, 'interp_method':interpolation})
    coeff = np.polyfit(x, y, 2)
    sse = float(np.square(y-k.Ds_y).sum()); total = float(np.square(y-y.mean()).sum())
    result.update(fitted=np.asarray(k.Ds_y).tolist(), x_normalized=k.x_normalized.tolist(),
        transformed_y_normalized=k.y_normalized.tolist(), difference=k.y_difference.tolist(),
        maxima_indices=k.maxima_indices.tolist(), minima_indices=k.minima_indices.tolist(),
        thresholds=k.Tmx.tolist(), all_knees=sorted(int(v) for v in k.all_knees),
        fit_r2=1-sse/total, raw_increasing_steps=int((np.diff(y)>0).sum()),
        raw_increasing_fraction=float((np.diff(y)>0).mean()),
        fitted_decreasing=bool(np.all(np.diff(k.Ds_y)<=1e-12)),
        fitted_convex=bool(coeff[0] > 0),
        quadratic_coefficients=coeff.tolist(), warnings=[str(m.message) for m in messages])
    if k.knee is None: return dict(result, reason='KneeLocator_returned_None')
    knee = int(k.knee)
    result.update(knee=knee, status='DETECTED', interior=bool(x[0]<knee<x[-1]))
    if not result['interior']:
        return dict(result,status='ENDPOINT_ONLY',reason='returned_knee_is_endpoint;not_an_internal_stage_boundary')
    if not result['fitted_decreasing'] or not result['fitted_convex']:
        result.update(status='DETECTED_WITH_SHAPE_CAUTION', reason='curve_not_fully_convex_decreasing;candidate_not_confirmed_boundary')
    return result


def segments(encoder_end, decoder_length):
    if (type(encoder_end) is not int or type(decoder_length) is not int
            or encoder_end < 1 or decoder_length < 1 or encoder_end+decoder_length >= config.LAYERS):
        return dict(status='INVALID_BOUNDARIES', encoder_end=encoder_end, decoder_length=decoder_length,
                    reason='missing_or_endpoint_or_overlap_or_empty_core')
    return dict(status='CANDIDATE', encoder=[1,encoder_end], encoder_end=encoder_end,
                decoder_length=decoder_length, decoder=[config.BOUNDARIES-decoder_length,config.LAYERS],
                core=[encoder_end+1,config.LAYERS-decoder_length], core_length=config.LAYERS-encoder_end-decoder_length,
                interpretation='representation_update_stage_candidate;not_optimal_loop_or_audio_fusion_proof')


def two_sided(adjacent, *, sensitivity=1., interpolation='polynomial', first=1, last=config.LAYERS):
    a = np.asarray(adjacent, dtype=np.float64)
    if a.shape != (config.LAYERS,) or not 1 <= first < last <= config.LAYERS: raise ValueError('thirty-two physical-layer updates required')
    front = locate(a[first-1:last], np.arange(first,last+1), sensitivity=sensitivity, interpolation=interpolation)
    e = front['knee']
    if e is None or not 1 <= e < config.LAYERS or not front.get('interior',True):
        return dict(status='NO_ENCODER_BOUNDARY', encoder=front, decoder=None, ranges=None)
    # A32,A31,...,A(e+1); fresh x=1,...,32-e is distance from the END, not original ID.
    back = locate(a[e:][::-1], sensitivity=sensitivity, interpolation=interpolation)
    if back['knee'] is not None and not back.get('interior',True):
        return dict(status='INVALID_DECODER_BOUNDARY',encoder=front,decoder=back,ranges=None,
                    decoder_original_layers=list(range(config.LAYERS,e,-1)),shape_caution=True)
    ranges = segments(e, back['knee'])
    return dict(status=ranges['status'], encoder=front, decoder=back, ranges=ranges,
                decoder_original_layers=list(range(config.LAYERS,e,-1)),
                shape_caution=front['status']!='DETECTED' or back['status']!='DETECTED')


def sensitivity(adjacent):
    variants = [('primary',dict())]
    variants += [(f'S_{s}',dict(sensitivity=s)) for s in (.5,2.)]
    variants += [('no_polynomial',dict(interpolation='interp1d')),
                 ('exclude_L1',dict(first=2))]
    variants += [(f'front_L1_{last}',dict(last=last)) for last in (15,20,25)]
    return {name:two_sided(adjacent,**kwargs) for name,kwargs in variants}


def stability(bootstrap_adjacent):
    rows = []; counters = {k:Counter() for k in ('status','encoder_end','decoder_length','core_length','joint')}
    for i, a in enumerate(bootstrap_adjacent):
        value = two_sided(a); e = value['encoder']['knee']; back=value.get('decoder')
        d = back['knee'] if back else None; r=value.get('ranges')
        valid = r is not None and r['status']=='CANDIDATE'
        rows.append(dict(repeat=i, status=value['status'], encoder_end=e, decoder_length=d,
                         core_length=r['core_length'] if valid else None,
                         shape_caution=value.get('shape_caution',True)))
        counters['status'][value['status']] += 1
        counters['encoder_end'][str(e)] += 1; counters['decoder_length'][str(d)] += 1
        counters['core_length'][str(r['core_length'] if valid else None)] += 1
        counters['joint'][f'{e},{d}' if valid else 'invalid'] += 1
    n=len(rows); valid=[r for r in rows if r['status']=='CANDIDATE']
    summary=dict(repeats=n, valid_joint_count=len(valid), valid_joint_fraction=len(valid)/n,
        shape_supported_joint_count=sum(not r['shape_caution'] for r in valid),
        shape_supported_joint_fraction=sum(not r['shape_caution'] for r in valid)/n,
        shape_caution_count=sum(r['shape_caution'] for r in rows),
        frequencies={k:{v:dict(count=c,fraction=c/n) for v,c in counts.items()} for k,counts in counters.items()})
    summary['conditional_quantiles']={k:np.quantile([r[k] for r in valid],[.025,.5,.975]).tolist() if valid else None
                                     for k in ('encoder_end','decoder_length','core_length')}
    summary['note']='Valid joint means non-overlapping internal knees, not mechanistic validity. Quantiles conditional on valid joint detection; shape cautions and failed/None cases retained. No forced knee.'
    return summary, rows
