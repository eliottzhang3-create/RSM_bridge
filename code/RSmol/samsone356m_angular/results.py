"""Merge all questions before statistics; CPU bootstrap and two-sided knees."""
from pathlib import Path
import csv
import os
import numpy as np
from . import config, storage, metrics, knees
from samsone_stage1 import common


def csv_write(path, rows):
    rows=list(rows)
    if not rows: return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def npz_write(path, **arrays):
    temp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def merge(a, manifest, identity):
    from .worker import journal, read_feature
    records=manifest['records'];parts=[]
    for rank in range(config.WORLD):
        root=a.output_dir/'ranks'/f'rank{rank:02d}'
        rows,_=journal(root/'samples.jsonl',identity,records,set(range(rank,len(records),config.WORLD)))
        done=storage.read_json(root/'done.json')
        if done['status']!='PASS' or done['run_sha256']!=identity['sha256']:raise ValueError('missing matching worker completion')
        parts.extend(rows)
    indices=[r['index'] for r in parts]
    if len(indices)!=len(set(indices)) or set(indices)!=set(range(len(records))):raise ValueError('merge missing/duplicate/unexpected questions')
    rows=sorted(parts,key=lambda r:r['index'])
    states=np.stack([read_feature(a.output_dir,identity,r).float().numpy() for r in records])
    # Converted BF16 -> FP32 exactly; features always last token, never pooled token means.
    npz_write(a.output_dir/'last_token_states.npz',states=states)
    storage.write_jsonl(a.output_dir/'decisions.jsonl',rows)
    storage.write_json(a.output_dir/'row_map.json',[dict(index=r['index'],key=r['key'],group=r['group'],
        category=r['category'],record_sha256=storage.object_sha(r),gold_index=r['gold_index'],
        choice_valid_mask=r['choice_valid_mask']) for r in records])
    files={n:common.file_sha(a.output_dir/n) for n in ('last_token_states.npz','decisions.jsonl','row_map.json')}
    value=storage.seal(dict(status='RAW_COMPLETE',run_sha256=identity['sha256'],task=a.task,n=len(rows),
        feature_shape=list(states.shape),stored_dtype='float32_exact_conversion_from_bfloat16',files=files))
    storage.write_json(a.output_dir/'raw_complete.json',value)
    return value


def load_raw(directory):
    directory=Path(directory);identity=storage.verify_seal(storage.read_json(directory/'run_config.json'))
    complete=storage.verify_seal(storage.read_json(directory/'raw_complete.json'))
    if (complete['status']!='RAW_COMPLETE' or complete['run_sha256']!=identity['sha256']
            or identity['protocol']!=config.protocol(complete['task'])):
        raise ValueError('raw completion identity differs')
    if any(common.file_sha(directory/n)!=digest for n,digest in complete['files'].items()):raise ValueError('merged raw artifact checksum differs')
    with np.load(directory/'last_token_states.npz',allow_pickle=False) as saved:states=saved['states']
    records=storage.read_json(directory/'row_map.json');rows=storage.read_rows(directory/'decisions.jsonl')
    if (states.shape!=(complete['n'],config.BOUNDARIES,config.HIDDEN) or states.dtype!=np.float32
            or len(rows)!=len(states) or len(records)!=len(rows)
            or len(rows)!=config.rows(complete['task'])):raise ValueError('merged raw shape/count differs')
    for i,(row,record) in enumerate(zip(rows,records)):
        if (row['index']!=i or record['index']!=i or row['key']!=record['key']
                or row['record_sha256']!=record['record_sha256'] or row['run_sha256']!=identity['sha256']):
            raise ValueError('merged raw order/record identity differs')
        metrics.validate_decision(record,row['decision'])
    return identity,complete,records,rows,states


def analyze(directory, destination, repeats=2000, seed=1234):
    identity,complete,records,rows,states=load_raw(directory)
    arrays=[metrics.distances(s) for s in states]
    angles=np.stack([v['angles'] for v in arrays]);norms=np.stack([v['norms'] for v in arrays])
    relative=np.stack([v['relative_update'] for v in arrays]);adjacent=np.diagonal(angles,offset=1,axis1=1,axis2=2)
    groups=np.array([r['group'] for r in records]);correct=np.array([r['decision']['correct'] for r in rows])
    # n=1..16 all estimated from the same single clean run, not 15 model calls.
    start=np.array([l for n in range(1,config.MAX_SPAN+1) for l in range(config.BOUNDARIES-n)])
    end=np.array([l+n for n in range(1,config.MAX_SPAN+1) for l in range(config.BOUNDARIES-n)])
    flat=angles[:,start,end]
    selectors=[('all',np.ones(len(rows),bool))]+[(str(g),groups==g) for g in sorted(set(groups))]
    selectors += [('correct_only_secondary',correct),('incorrect_only_secondary',~correct)]
    settings=storage.seal(dict(raw_sha256=complete['sha256'],bootstrap_repeats=repeats,seed=seed,
        algorithm='vendored_kneed_0.8.5_numpy_scipy_compat',kneedle_parameters=knees.BASE,
        implementation={p.relative_to(config.PACKAGE).as_posix():common.file_sha(p)
                        for p in [config.PACKAGE/'metrics.py',config.PACKAGE/'knees.py',config.PACKAGE/'results.py',
                                  *sorted((config.PACKAGE/'vendor').glob('*.py'))]}))
    destination=Path(destination);curves=[];norm_table=[];matrix_table=[];bounds={};boot_rows=[];skipped=[]
    with storage.output_lock(destination):
        storage.claim(destination,settings)
        # claim uses run_config.json only for this CPU analysis subdirectory.
        for gi,(group,ix) in enumerate(selectors):
            if not ix.any():skipped.append(dict(group=group,reason='zero_questions'));continue
            values=flat[ix];boot=metrics.boot_means(values,repeats,seed+gi)
            ci=np.quantile(boot,[.025,.975],axis=0)
            means=values.mean(0);medians=np.median(values,axis=0)
            for j,(lo,hi) in enumerate(zip(start,end)):
                curves.append(dict(group=group,n_questions=int(ix.sum()),span=int(hi-lo),boundary_from=int(lo),
                    boundary_to=int(hi),physical_layer_first=int(lo+1),physical_layer_last=int(hi),
                    mean=float(means[j]),median=float(medians[j]),std=float(values[:,j].std()),
                    ci_low=float(ci[0,j]),ci_high=float(ci[1,j])))
            mean_adjacent=adjacent[ix].mean(0)
            sensitivity=knees.sensitivity(mean_adjacent)
            stability,bs=knees.stability(boot[:,:config.LAYERS])
            for r in bs:boot_rows.append(dict(group=group,**r))
            bounds[group]=dict(n=int(ix.sum()),correct=int(correct[ix].sum()),accuracy=float(correct[ix].mean()),
                primary=sensitivity['primary'],sensitivity=sensitivity,stability=stability,
                mean_adjacent=mean_adjacent.tolist(),metric='mean_of_question_angles_not_angle_of_mean_vector')
            matrix=angles[ix].mean(0)
            for i in range(config.BOUNDARIES):
                for j in range(config.BOUNDARIES):matrix_table.append(dict(group=group,boundary_i=i,boundary_j=j,mean_angle=float(matrix[i,j])))
            for l in range(config.BOUNDARIES):
                norm_table.append(dict(group=group,boundary=l,n_questions=int(ix.sum()),mean_norm=float(norms[ix,l].mean()),
                    median_norm=float(np.median(norms[ix,l])),relative_update_into_next_layer_mean=float(relative[ix,l].mean()) if l<config.LAYERS else None))
            print(__import__('json').dumps(dict(event='ANGULAR_GROUP_ANALYZED',group=group,n=int(ix.sum()),
                 candidate=sensitivity['primary']['ranges'],bootstrap_valid_fraction=stability['valid_joint_fraction'])),flush=True)
        npz_write(destination/'angular_distances.npz',angles=angles,adjacent=adjacent,norms=norms,relative_update=relative)
        csv_write(destination/'curves.csv',curves);csv_write(destination/'mean_distance_matrix.csv',matrix_table)
        csv_write(destination/'norms.csv',norm_table);csv_write(destination/'bootstrap_boundaries.csv',boot_rows)
        storage.write_json(destination/'boundaries.json',bounds)
        from .plot import render
        plots=render(destination)
        report=dict(status='PASS' if plots['status']=='PASS' else 'PASS_NUMERIC_PLOTS_UNAVAILABLE',
            schema=config.SCHEMA,task=complete['task'],n=complete['n'],baseline_correct=int(correct.sum()),
            baseline_accuracy=float(correct.mean()),forward='full32_clean_native_BF16_no_generation',
            raw_sha256=complete['sha256'],analysis_sha256=settings['sha256'],bootstrap_repeats=repeats,
            bootstrap_seed=seed,kneedle_source=storage.read_json(config.PACKAGE/'vendor/provenance.json'),
            skipped_groups=skipped,plots=plots,boundary_interpretation='exploratory_representation_update_candidates_not_confirmed_fusion_or_optimal_loop',
            primary_ranges=bounds['all']['primary']['ranges'],
            boundary_valid_fraction=bounds['all']['stability']['valid_joint_fraction'])
        storage.write_json(destination/'analysis_report.json',report)
    return report


def main(argv=None):
    from .arguments import parse
    a=parse(argv)
    if a.check_args:
        print(__import__('json').dumps(common.printable(a)));return 0
    if storage.read_json(a.output_dir/'raw_complete.json')['task']!=a.task:raise ValueError('requested task differs from saved output')
    report=analyze(a.output_dir,a.analysis_dir,a.bootstrap_repeats,a.bootstrap_seed)
    print(__import__('json').dumps(dict(status=report['status'],analysis_dir=str(a.analysis_dir))));return 0


if __name__=='__main__':raise SystemExit(main())
