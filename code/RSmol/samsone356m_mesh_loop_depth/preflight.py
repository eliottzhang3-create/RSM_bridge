"""One strict CPU model admission per variant, all-order text checks, unchanged inputs."""
import importlib,json,traceback
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.preflight import asset_identity
from . import config,data,reference
def admission(a,device='cpu'):
 from samsone_stage1 import environment
 config.parents();env=environment.check()
 if env['status']!='ENVIRONMENT_READY':raise RuntimeError('existing offline environment failed')
 ref=reference.identity(a.output_root);directory=a.output_root/'reference';rows,catalog_audit=data.catalog(a)
 if rows!=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8')):raise ValueError('new catalog differs from A')
 plan=data.prepare_plan(a,rows);runtime=importlib.import_module(config.MODELS[a.variant]['runtime']);instance,audit=runtime.construct(a,device=device,dtype='float32')
 descriptions=[data.describe(instance,r)for r in rows]
 if[data.base_description(d)for d in descriptions]!=json.loads((directory/'prompts.json').read_text(encoding='utf-8')):raise ValueError('native prompts/BPE differ from A')
 rotation=[]
 for row in rows:
  for shift,order,view in data.rotations(row):
   if shift:rotation.append(dict(row_index=row['row_index'],shift=shift,order=order,description_sha256=config.sha(data.describe(instance,view))))
 bindings=dict(catalog=config.sha(rows),prompts=config.sha(descriptions),rotations=config.sha(rotation),audio_plan=config.sha(plan),checkpoint=audit['checkpoint_sha256'],assets=asset_identity(audit),source=config.source_identity(),reference=config.sha(ref))
 for key,value in bindings.items():
  expected=getattr(a,'expected_'+key+'_sha256',None)
  if expected is not None and expected!=value:raise ValueError('sealed admission changed: '+key)
 # Trained datasets are identity metadata only; no training manifest/audio scan.
 return instance,rows,descriptions,plan,dict(status='READY_FOR_GPU',variant=a.variant,bindings=bindings,model=audit,dataset_audit=catalog_audit,environment=env,
  training_dataset_seal=audit.get('s2_restore',{}).get('training_dataset_seal_recorded'),count=sum(len(config.inventory(a.task,r))for r in rows))
def main(argv=None):
 a=config.resolve(config.parser().parse_args(argv));common.offline()
 if a.check_args:print(json.dumps(dict(status='PREVIEW_ONLY',task=a.task,checkpoint=str(a.checkpoint),protocol=config.protocol())));return 0
 try:
  import torch
  torch.set_num_threads(1);instance,_,_,plan,report=admission(a);report['prepared_audio_plan']=plan;del instance
 except Exception as exc:report=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
 if a.report:common.write_json(a.report,report)
 print(json.dumps(report,ensure_ascii=False),flush=True);return int(report['status']!='READY_FOR_GPU')
if __name__=='__main__':raise SystemExit(main())
