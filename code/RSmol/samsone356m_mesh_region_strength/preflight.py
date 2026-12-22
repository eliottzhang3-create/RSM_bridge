"""CPU admission once per model, canonical donors and strict prior-result provenance."""
import importlib,json,traceback
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.preflight import asset_identity
from . import config,data,reuse
def admission(a,device='cpu'):
 from samsone_stage1 import environment
 config.parents();env=environment.check()
 if env['status']!='ENVIRONMENT_READY':raise RuntimeError('existing offline environment failed')
 rows,catalog_audit=data.catalog(a);plan=data.prepare_plan(a,rows)
 runtime=importlib.import_module(config.MODELS[a.variant]['runtime']);instance,audit=runtime.construct(a,device=device,dtype='float32')
 descriptions=[data.describe(instance,r) for r in rows];rotation=[]
 for row in rows:
  for shift,order,view in data.rotations(row):
   if shift:rotation.append(dict(row_index=row['row_index'],shift=shift,order=order,description_sha256=config.sha(data.describe(instance,view))))
 bindings=dict(catalog=config.sha(rows),prompts=config.sha(descriptions),rotations=config.sha(rotation),audio_plan=config.sha(plan),
  checkpoint=audit['checkpoint_sha256'],assets=asset_identity(audit),source=config.source_identity())
 prior=reuse.Prior(a,rows,descriptions,bindings);bindings['reuse']=config.sha(prior.identity)
 for key,value in bindings.items():
  expected=getattr(a,'expected_'+key+'_sha256',None)
  if expected is not None and expected!=value:raise ValueError('sealed admission changed: '+key)
 return instance,rows,descriptions,plan,prior,dict(status='READY_FOR_GPU',variant=a.variant,bindings=bindings,model=audit,
  dataset_audit=catalog_audit,environment=env,reuse=prior.identity,conditions_per_view=len(config.conditions(a.variant)),
  canonical_audio_plan_sha256=config.sha(plan),count=sum(len(config.inventory(a.task,r)) for r in rows))
def main(argv=None):
 a=config.resolve(config.parser().parse_args(argv))
 if a.check_args:
  print(json.dumps(dict(status='PREVIEW_ONLY',task=a.task,checkpoint=str(a.checkpoint),protocol=config.protocol())));return 0
 try:
  instance,_,_,plan,_,report=admission(a);report['prepared_audio_plan']=plan;del instance
 except Exception as exc:report=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
 if a.report:common.write_json(a.report,report)
 print(json.dumps(report,ensure_ascii=False),flush=True);return int(report['status']!='READY_FOR_GPU')
if __name__=='__main__':raise SystemExit(main())
