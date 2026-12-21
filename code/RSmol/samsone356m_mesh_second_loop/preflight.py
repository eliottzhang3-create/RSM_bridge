"""CPU-only exact model restore and metadata admission; no optimizer, no full audio scan."""
import importlib
import json
import traceback
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.preflight import asset_identity
from . import config,data,reuse

def admission(a,device='cpu'):
    from samsone_stage1 import environment
    config.parents()
    env=environment.check()
    if env['status']!='ENVIRONMENT_READY': raise RuntimeError('offline environment failed: '+repr(env))
    rows,dataset=data.catalog(a)
    runtime=importlib.import_module(config.MODELS[a.variant]['runtime'])
    instance,audit=runtime.construct(a,device=device,dtype='float32')
    descriptions=[data.describe(instance,row) for row in rows]
    rotated=[]
    for row in rows:
        for shift,order,view in data.rotations(row):
            if shift:
                d=data.describe(instance,view)
                rotated.append(dict(row_index=row['row_index'],shift=shift,order=order,
                    normalized=d['normalized'],token_ids=d['token_ids'],description_sha256=config.sha(d)))
    actual=dict(catalog=config.sha(rows),prompts=config.sha(descriptions),checkpoint=audit['checkpoint_sha256'],
        rotations=config.sha(rotated),source=config.source_identity(),assets=asset_identity(audit))
    prior=reuse.Prior(a,rows,descriptions,actual)
    actual['reuse']=config.sha(prior.identity)
    for k,v in actual.items():
        expected=getattr(a,'expected_'+k+'_sha256',None)
        if expected is not None and expected!=v: raise ValueError('CPU/GPU admission binding changed: '+k)
    return instance,rows,descriptions,prior,dict(status='READY_FOR_GPU',variant=a.variant,bindings=actual,
        dataset_audit=dataset,model=audit,environment=env,reuse=prior.identity,
        decision_count=sum(len(data.inventory(r)) for r in rows),rotated_inputs=sum(len(r['choices'])-1 for r in rows))

def main(argv=None):
    a=config.resolve(config.parser().parse_args(argv))
    try:
        instance,_,_,_,report=admission(a)
        del instance
    except Exception as exc:
        report=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    if a.report: common.write_json(a.report,report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return int(report['status']!='READY_FOR_GPU')

if __name__=='__main__': raise SystemExit(main())
