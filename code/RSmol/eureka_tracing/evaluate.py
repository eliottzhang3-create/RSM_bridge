"""Durable complete-cohort merge, independent of weights and audio."""
from eureka_analysis import config,storage

def parts(a,name,manifest,expected):
    from .worker import journal
    from .results import merge
    identity=storage.verify_seal(storage.read_json(a.output_dir/'run_config.json'))
    rows=[]
    for rank in range(config.WORLD):
        order=manifest['shuffle_order'] if name=='screening' else list(expected)
        root=a.output_dir/'ranks'/f'rank{rank:02d}'
        done=storage.read_json(root/'done.json')
        if done['status']!='PASS' or done['run_sha256']!=identity['sha256']: raise ValueError('worker completion differs')
        part,_=journal(root/f'{name}.jsonl',identity,manifest['records'],set(order[rank::config.WORLD]))
        rows.extend(part)
    return merge([rows],expected)

def finalize(a,manifest):
    from . import results
    from .plot import render
    from eureka_angular.metrics import validate_decision
    identity=storage.verify_seal(storage.read_json(a.output_dir/'run_config.json'))
    if identity['manifest_sha256']!=manifest['manifest_sha256']: raise ValueError('final manifest differs')
    completion=a.output_dir/'complete.json'
    if completion.exists():
        saved=storage.verify_seal(storage.read_json(completion))
        if saved['run_sha256']!=identity['sha256'] or any(storage.file_sha(a.output_dir/p)!=d for p,d in saved['journals'].items()):
            raise ValueError('completed tracing journal identity/content changed')
    screen=parts(a,'screening',manifest,range(len(manifest['records'])))
    for row in screen:
        record=manifest['records'][row['index']]
        for key in ('clean','silent'): validate_decision(record,row[key])
        if (row['eligible'],row['reason'])!=results.eligible(record,row['clean'],row['silent']): raise ValueError('screening eligibility differs')
    selection=results.select(manifest,screen)
    if selection!=storage.read_json(a.output_dir/'selection.json'): raise ValueError('global selection differs')
    if selection['status']!='SELECTED': return dict(status=selection['status'],selection=selection)
    if a.stage=='select': return dict(status='SELECTION_ONLY_PASS',selection=selection)
    chosen=selection['selected_indices'];layers={}
    lookup={row['index']:row for row in screen}
    for layer in range(1,config.LAYERS+1):
        rows=parts(a,f'patch_{layer:02d}',manifest,chosen)
        for row in rows:
            if row['layer']!=layer or row['selection_sha256']!=selection['sha256']: raise ValueError('patch layer/selection differs')
            validate_decision(manifest['records'][row['index']],row['decision'])
            if layer==config.LAYERS and row['decision']!=lookup[row['index']]['clean']:
                raise ValueError('saved final-layer restoration differs from clean decision')
        layers[layer]=rows
    destination=a.analysis_dir
    with storage.output_lock(destination):
        settings=storage.seal(dict(run_sha256=identity['sha256'],selection_sha256=selection['sha256'],
            bootstrap_repeats=a.bootstrap_repeats,bootstrap_seed=a.bootstrap_seed,
            implementation={p.name:storage.text_sha(p) for p in
                [config.ROOT/'eureka_tracing'/n for n in ('results.py','plot.py','evaluate.py')]}))
        storage.claim(destination,settings)
        report=results.tracing(destination,manifest,selection,screen,layers,
            repeats=a.bootstrap_repeats,seed=a.bootstrap_seed)
        report.update(selection=selection,analysis_dir=str(destination),plots=render(destination,'tracing'))
        if report['plots']['status']!='PASS': report['status']='PASS_NUMERIC_PLOTS_UNAVAILABLE'
        storage.write_json(destination/'analysis_report.json',report)
    storage.write_json(a.output_dir/'complete.json',storage.seal(dict(status='COMPLETE',run_sha256=identity['sha256'],
        selection_sha256=selection['sha256'],selected=len(chosen),layers=config.LAYERS,
        journals={str(p.relative_to(a.output_dir)):storage.file_sha(p) for p in sorted((a.output_dir/'ranks').glob('rank*/patch_*.jsonl'))})))
    return report
