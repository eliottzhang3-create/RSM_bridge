"""Read-only audit and compact extraction of returned records; no inference."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mizar_ced_loop_exit_analysis import storage, reports, scoring
from mizar_ced_native_slots_analysis import worker, config

SOURCE = Path(r'C:\Xlance\assets\InnerAnalysis\mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1')
REGIONS = ('audio', 'sep', 'question', 'options', 'eos', 'padding', 'boundary', 'special', 'decision')
METRICS = ('correct','nll_choice','nll_vocab','normalized_choice_entropy','letter_mass',
           'gold_margin','prediction_index','log_letter_mass','vocabulary_entropy','top1_top2_margin')


def vec(item):
    return [np.nan if item.get(k) is None else float(item[k]) for k in METRICS]


def region_values(item):
    return np.asarray([item[r]['mean'] for r in REGIONS], dtype=float)


def validate_scientific_row(row,target):
    # Linux and Windows libm exp can differ by a few ulps. Journal SHA is exact;
    # independently recalculated derived probabilities use an explicit tolerance.
    maximum=0.
    def equal(a,b):
        nonlocal maximum
        if isinstance(b,list):
            assert isinstance(a,list) and len(a)==len(b)
            for x,y in zip(a,b):equal(x,y)
        elif isinstance(b,float):
            error=abs(a-b);maximum=max(maximum,error)
            assert error<=5e-11*max(1.,abs(b)),(a,b)
        else:assert a==b,(a,b)
    assert row['schema']==config.SCHEMA and row['target']==target
    assert set(row['conditions'])==set(config.CONDITIONS)
    for condition in config.CONDITIONS:
        item=row['conditions'][condition]
        assert set(item['readouts'])==set(worker.parent_config.TARGETS[target]['readouts'])
        assert item['execution']['physical_schedule']==list(worker.parent_config.SCHEDULE)
        inp=item['input_audit']
        binding={k:inp[k] for k in ('prompt_token_ids','candidate_token_ids','waveform_sha256')}
        binding['metadata_input_sha256']=row['metadata_input_sha256']
        assert inp['comparison_input_sha256']==storage.digest(binding)
        assert len(inp['prompt_token_ids'])==256 and len(set(inp['candidate_token_ids']))==len(row['choices'])
        all_items=list(item['readouts'].values())
        for name,z in item['readouts'].items():
            assert z['execution']['physical_schedule']==(list(worker.parent_config.SCHEDULE) if name.endswith('t2') else list(range(20)))
        if target=='mesh':
            assert set(item['lenses'])==set(config.PHASES)
            for lenses in item['lenses'].values():
                assert set(lenses)=={*(f'slot{i}' for i in range(5)),'native_read'}
                all_items.extend(lenses.values())
        for z in all_items:
            expected=scoring.selected(row,z['option_logits'],z['vocabulary_logsumexp'],z['vocabulary_entropy'],z['vocabulary_argmax_id'])
            for k,v in expected.items():equal(z[k],v)
    return maximum


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    audit = {'scope':'returned_records_only_no_npz_no_inference','models':{},'source_files':{}}
    metas, all_arrays, identities = {}, {}, {}
    for target in ('mesh','recursive'):
        directory = SOURCE/target
        identity = storage.read_json(directory/'run_config.json')
        identities[target] = identity
        report = storage.read_json(directory/'analysis_report.json')
        manifest = storage.read_json(directory/'input_manifest.json')
        assert report['status']=='PASS' and report['questions']==2000
        assert manifest['dataset_sha256']==storage.digest(manifest['records'])==identity['dataset_sha256']
        assert report['parameter_buffer_sha256_before']==report['parameter_buffer_sha256_after']
        expected = [r for b in ('mmau','mmar') for r in manifest['records'][b]]
        names = worker.parent_config.TARGETS[target]['readouts']
        arrays, metadata, counts = {}, [], Counter()
        behavior, lens_values = [], []
        extra = {k:[] for k in ('layer_rms','loop_cos','loop_relative','source_rms')}
        if target=='mesh':
            extra.update({k:[] for k in ('route','route_entropy','route_argmax','memory_rms','slot_cos',
                'update_rms','source_coef','source_proj','source_component_rms','slot_proj','slot_component_rms',
                'cancel','read_rms','loop_route_jsd','clean_silence_route_jsd')})
        hashes, max_identity_error, anchors, max_metric_error = [], 0., Counter(),0.
        with (directory/'questions.jsonl').open(encoding='utf-8') as stream:
            for i,line in enumerate(stream):
                row = storage.validate_record(json.loads(line))
                max_metric_error=max(max_metric_error,validate_scientific_row(row,target))
                assert all(row.get(k)==v for k,v in expected[i].items()),row['key']
                assert row['row_index']==i%1000 and row['benchmark']==('mmau' if i<1000 else 'mmar')
                assert storage.digest(row['original_record'])==row['original_record_sha256']
                counts['questions']+=1
                counts['unmapped_gold']+=row['gold_index'] is None
                counts['full_trace_declared']+=bool(row['full_source_trace'])
                counts['prompt_truncated']+=bool(row['prompt_truncated'])
                counts['decision_'+row['regions']['decision_underlying_region']]+=1
                hashes.append({c:row['conditions'][c]['input_audit']['comparison_input_sha256'] for c in config.CONDITIONS})
                metadata.append({k:row[k] for k in ('key','benchmark','group','sub_category','question','choices','gold_index','answer')})
                cs = [row['conditions'][c] for c in config.CONDITIONS]
                behavior.append([[vec(c['readouts'][n]) for n in names] for c in cs])
                for c_name,c in zip(config.CONDITIONS,cs):
                    if c['native_equivalence']:
                        a=c['native_equivalence']; assert a['status']=='PASS' and a['observer_vs_unobserved_max_abs']==0
                        anchors[c_name]+=1
                    for item in c['readouts'].values():
                        if item['nll_choice'] is not None:
                            error=abs(item['nll_vocab']-item['nll_choice']+item['log_letter_mass'])
                            max_identity_error=max(max_identity_error,error)
                observations=[c['observation'] for c in cs]
                for key,path in (('layer_rms',('layers','rms')),('loop_cos',('layers','loop1_loop2_output_cosine')),
                    ('loop_relative',('layers','loop1_loop2_relative_change')),('source_rms',('sources','rms'))):
                    extra[key].append([region_values(o[path[0]][path[1]]) for o in observations])
                if target=='mesh':
                    for o in observations:
                        assert o['native_reconstruction']['status']=='PASS'
                        assert max(o['native_reconstruction']['max_abs_error_by_phase'])==0
                    lens_values.append([[[vec(c['lenses'][p][s]) for s in [*(f'slot{b}' for b in range(5)),'native_read']]
                        for p in config.PHASES] for c in cs])
                    extra['route'].append([[[region_values(o['routing'][p+'/'+d]['probabilities'])
                        for d in ('write','read')] for p in config.PHASES] for o in observations])
                    for key,metric in (('route_entropy','entropy'),('route_argmax','argmax_assignment')):
                        extra[key].append([[[region_values(o['routing'][p+'/'+d][metric])
                            for d in ('write','read')] for p in config.PHASES] for o in observations])
                    for key,metric in (('memory_rms','rms'),('slot_cos','slot_cosine')):
                        extra[key].append([[region_values(o['memory'][p][metric]) for p in config.MEMORY_PHASES] for o in observations])
                    extra['update_rms'].append([[region_values(o['memory'][p]['update_rms']) for p in config.PHASES] for o in observations])
                    for key,metric in (('source_coef','read_source_coefficients'),('source_proj','read_source_projection_fraction'),
                        ('source_component_rms','read_source_rms'),('slot_proj','read_component_projection_fraction'),
                        ('slot_component_rms','read_component_rms'),('cancel','read_cancellation_ratio'),('read_rms','read_rms')):
                        extra[key].append([[region_values(o['read'][p][metric]) for p in config.PHASES] for o in observations])
                    extra['loop_route_jsd'].append([[region_values(o['loop_routing'][d]['jsd']) for d in ('write','read')] for o in observations])
                    extra['clean_silence_route_jsd'].append([[region_values(row['clean_silence_observation']['routing'][p+'/'+d]['jsd'])
                        for d in ('write','read')] for p in config.PHASES])
                if (i+1)%500==0: print(target,i+1,flush=True)
        assert counts['questions']==2000 and len({m['key'] for m in metadata})==2000
        assert counts['full_trace_declared']==100
        arr={'behavior':np.asarray(behavior),**{k:np.asarray(v,dtype=float) for k,v in extra.items()}}
        if target=='mesh':arr['lenses']=np.asarray(lens_values,dtype=float)
        # Recompute all supplied behavior means; this does not rely on CSV claims.
        summary=storage.read_json(directory/'summary.json')
        discrepancy=0.
        for rec in summary['summary']:
            cohort=rec['cohort']
            mask=np.ones(2000,dtype=bool) if cohort=='all' else np.asarray([
                m['benchmark']==cohort if '/' not in cohort else m['benchmark']+'/'+m['group']==cohort for m in metadata])
            cond,name=rec['readout'].split('/')
            a=arr['behavior'][mask,config.CONDITIONS.index(cond),names.index(name)]
            for j,metric in enumerate(METRICS[:6]):
                label='accuracy' if metric=='correct' else metric+'_mean'
                if label in rec:discrepancy=max(discrepancy,abs(float(np.nanmean(a[:,j]))-rec[label]))
        assert discrepancy<1e-10,discrepancy
        np.savez_compressed(HERE/(target+'_compact.npz'),**arr)
        metas[target]=metadata;all_arrays[target]=arr
        for p in directory.iterdir():
            if p.is_file() and p.suffix in ('.json','.jsonl','.csv'):
                audit['source_files'][target+'/'+p.name]={'bytes':p.stat().st_size,'sha256':storage.file_sha(p)}
        audit['models'][target]={'status':'PASS_RECORDS_ONLY','counts':dict(counts),'native_anchors':dict(anchors),
            'behavior_decisions':arr['behavior'].shape[0]*arr['behavior'].shape[1]*arr['behavior'].shape[2],
            'lens_decisions':int(np.prod(arr['lenses'].shape[:-1])) if target=='mesh' else 0,
            'arrays_present_locally':(directory/'arrays').is_dir(),'nll_identity_max_abs':max_identity_error,
            'recomputed_summary_max_abs':discrepancy,'derived_metric_recalculation_max_abs':max_metric_error,
            'derived_metric_tolerance':'5e-11_abs_relative_for_cross_platform_libm_only_journal_SHA_exact',
            'shapes':{k:list(v.shape) for k,v in arr.items()},
            'report':report,'comparison_inputs':hashes}
    assert identities['mesh']['sources']==identities['recursive']['sources']
    assert identities['mesh']['dataset_sha256']==identities['recursive']['dataset_sha256']
    assert identities['mesh']['trace_keys']==identities['recursive']['trace_keys']
    assert metas['mesh']==metas['recursive']
    assert audit['models']['mesh']['comparison_inputs']==audit['models']['recursive']['comparison_inputs']
    for item in audit['models'].values():item.pop('comparison_inputs')
    audit['cross_model_same_inputs']=2000
    audit['status']='PASS_RETURNED_RECORDS_ARRAY_COMPLETENESS_NOT_VERIFIABLE'
    (HERE/'metadata.json').write_text(json.dumps(metas['mesh'],ensure_ascii=False),encoding='utf-8')
    (HERE/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v['counts'] for k,v in audit['models'].items()},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
