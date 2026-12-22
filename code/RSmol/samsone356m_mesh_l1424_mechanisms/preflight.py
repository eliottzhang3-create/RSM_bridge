"""One complete CPU model admission per model; every requested task receives sealed bindings."""
import importlib
import json
import traceback
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.preflight import asset_identity
from . import config,data

def admission(a,device='cpu',plan=None):
 from samsone_stage1 import environment
 config.parents();env=environment.check()
 if env['status']!='ENVIRONMENT_READY':raise RuntimeError('existing offline environment failed')
 rows,catalog_audit=data.catalog(a)
 plan=plan or (json.loads(a.audio_plan_json.read_text(encoding='utf-8')) if getattr(a,'audio_plan_json',None) else data.audio_plan(a,rows))
 data.verify_plan(rows,plan)
 runtime=importlib.import_module(config.MODELS[a.variant]['runtime'])
 instance,audit=runtime.construct(a,device=device,dtype='float32')
 descriptions=[data.describe(instance,row) for row in rows];rotation=[]
 for row in rows:
  for shift,order,view in data.rotations(row):
   if shift:
    d=data.describe(instance,view);rotation.append(dict(row_index=row['row_index'],shift=shift,order=order,description_sha256=config.sha(d)))
 bindings=dict(catalog=config.sha(rows),prompts=config.sha(descriptions),rotations=config.sha(rotation),audio_plan=config.sha(plan),
  checkpoint=audit['checkpoint_sha256'],assets=asset_identity(audit),source=config.source_identity())
 for k,v in bindings.items():
  expected=getattr(a,'expected_'+k+'_sha256',None)
  if expected is not None and expected!=v:raise ValueError('sealed admission binding changed: '+k)
 return instance,rows,descriptions,plan,dict(status='READY_FOR_GPU',variant=a.variant,bindings=bindings,model=audit,
  dataset_audit=catalog_audit,environment=env,source_folds=len({r['source_fold'] for r in plan}),
  donor_duration_errors=dict(mean=sum(r['duration_relative_error'] for r in plan)/len(plan),max=max(r['duration_relative_error'] for r in plan)),
  count=sum(len(config.inventory(a.task,r)) for r in rows))

def main(argv=None):
 a=config.resolve(config.parser().parse_args(argv))
 if a.check_args:
  print(json.dumps(dict(status='PREVIEW_ONLY',task=a.task,checkpoint=str(a.checkpoint),protocol=config.protocol())));return 0
 try:
  instance,_,_,plan,report=admission(a);report['prepared_audio_plan']=plan;del instance
 except Exception as exc:report=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
 if a.report:common.write_json(a.report,report)
 print(json.dumps(report,ensure_ascii=False),flush=True)
 return int(report['status']!='READY_FOR_GPU')
if __name__=='__main__':raise SystemExit(main())
