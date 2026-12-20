"""Independent algebra, table and source-preservation checks on the analysis."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from extract import SOURCE, REGIONS, METRICS

HERE=Path(__file__).resolve().parent


def main():
    audit=json.loads((HERE/'audit.json').read_text(encoding='utf-8'))
    stat=json.loads((HERE/'statistics.json').read_text(encoding='utf-8'))
    meta=json.loads((HERE/'metadata.json').read_text(encoding='utf-8'))
    mesh=dict(np.load(HERE/'mesh_compact.npz'))
    for name,item in audit['source_files'].items():
        path=SOURCE/name
        assert path.stat().st_size==item['bytes']
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(4*1024**2),b''):digest.update(chunk)
        assert digest.hexdigest()==item['sha256'],name
    route=mesh['route'];expected=np.zeros_like(mesh['source_coef'][:,:,:,8])
    for p in range(3):
        r=route[:,:,p,1,8]
        expected[:,:,p,0]=r[:,:,0]
        for stage in range(p+1):
            expected[:,:,p,stage+1]=np.sum(r*route[:,:,stage,0,8],axis=-1)
    error=float(np.max(abs(expected-mesh['source_coef'][:,:,:,8])))
    assert error<1e-10,error
    slot_projection_sum=float(np.max(abs(mesh['slot_proj'][:,:,:,8].sum(axis=-1)-1)))
    source_projection_sum=float(np.max(abs(mesh['source_proj'][:,:,:,8].sum(axis=-1)-1)))
    assert slot_projection_sum<1e-5 and source_projection_sum<1e-5
    slot_rms=mesh['memory_rms'][:,:,1:,8]*route[:,:,:,1,8]
    slot_error=float(np.max(abs(slot_rms-mesh['slot_component_rms'][:,:,:,8])))
    assert slot_error<1e-5,slot_error
    source_rms=mesh['source_rms'][:,:,8,None,:]*expected
    source_error=float(np.max(abs(source_rms-mesh['source_component_rms'][:,:,:,8])))
    assert source_error<1e-9,source_error
    lookup={r['key']:i for i,r in enumerate(meta)}
    route_rows=0;lens_rows=0
    with (SOURCE/'mesh/routing_question_means.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            i=lookup[row['key']];c=['clean','silence'].index(row['condition'])
            p=['prefix','loop1','loop2'].index(row['phase']);d=['write','read'].index(row['direction']);r=REGIONS.index(row['region'])
            assert np.max(abs(np.array([float(row[f'p{j}']) for j in range(5)])-route[i,c,p,d,r]))<1e-12
            route_rows+=1
    with (SOURCE/'mesh/decision_lenses.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            i=lookup[row['key']];c=['clean','silence'].index(row['condition'])
            p=['prefix','loop1','loop2'].index(row['phase']);slot=row['slot_or_read']
            s=5 if slot=='native_read' else int(slot[4:])
            assert mesh['lenses'][i,c,p,s,0]==float(row['correct']=='True')
            for label in ('nll_choice','nll_vocab','letter_mass','normalized_choice_entropy'):
                v=mesh['lenses'][i,c,p,s,METRICS.index(label)]
                assert (not row[label] and np.isnan(v)) or abs(v-float(row[label]))<1e-12
            lens_rows+=1
    assert lens_rows==72000
    for r in stat['probability_changes']:
        assert abs(r['nll_vocab']['mean']-r['nll_choice']['mean']-r['mass_penalty']['mean'])<1e-12
    html=(HERE/'mizar-native-slots-analysis.html').read_text(encoding='utf-8')
    assert html.count('<svg ')==66 and 'src="http' not in html
    output={'status':'PASS_RECORDS_ANALYSIS','source_files_unchanged':len(audit['source_files']),
        'decision_source_coefficient_formula_max_abs':error,'decision_slot_projection_sum_error':slot_projection_sum,
        'decision_source_projection_sum_error':source_projection_sum,'decision_slot_component_rms_error':slot_error,
        'decision_source_component_rms_error':source_error,'routing_csv_rows_matched':route_rows,
        'lens_csv_rows_matched':lens_rows,'nll_decomposition':'PASS_same_valid_GT_subset',
        'embedded_svg_variants':66,'complete_original_npz_audit':'NOT_POSSIBLE_MISSING',
        'new_inference':'NOT_RUN'}
    (HERE/'analysis-validation.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output))


if __name__=='__main__':main()
