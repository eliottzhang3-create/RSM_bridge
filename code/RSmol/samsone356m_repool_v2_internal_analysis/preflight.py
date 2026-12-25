"""Full CPU dataset/model admission; never submits a GPU job."""
import importlib,json,traceback
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.preflight import asset_identity
from . import config,data,util

def admission(a,device='cpu'):
 import torch
 torch.set_num_threads(1);torch.manual_seed(1234)
 source=config.source_identity();rows,da=data.catalog(a)
 spec=config.registration(a.variant);runtime=importlib.import_module(spec['runtime']);instance,ma=runtime.construct(a,device=device,dtype='float32')
 from .branch import parameter_audit
 ma['learned_RePool_parameters']=parameter_audit(instance.model.text_model.model.model.repool,instance.model.projector)
 plan=data.prepare_plan(a,rows,instance);views=[]
 for row in rows:
  vv=[]
  for shift,order,view in data.rotations(row):
   d=data.describe(instance,view);q=data.query_description(instance,view)
   if len(q['option_ids'])+52!=len(d['fine_regions']):raise ValueError('query/full BPE alignment')
   vv.append(dict(shift=shift,order=order,description=d,query=q))
  views.append(vv)
 for i,m in enumerate(plan['rows']):
  j=m['query_donor_row']
  if j is not None:
   for s in range(len(rows[i]['choices'])):
    a_ids=set(x for x in views[i][s]['query']['option_ids']if x>=-1);b_ids=set(x for x in views[j][s]['query']['option_ids']if x>=-1)
    if a_ids!=b_ids:raise ValueError('Query-Donor changes native BPE region support/prior')
 bindings=dict(catalog=common.sha(rows),views=common.sha(views),plan=common.sha(plan),checkpoint=ma['checkpoint_sha256'],assets=asset_identity(ma),source=source)
 binding=common.sha(bindings)
 if a.expected_binding is not None and a.expected_binding!=binding:raise ValueError('CPU/GPU admitted binding changed')
 report=dict(status='READY_FOR_GPU',task=a.task,bindings=bindings,binding_hash=binding,model=ma,dataset=da,
  expected_main_decisions=sum(len(config.inventory(f'{a.variant}_{a.benchmark}_main',r,plan['rows'][i]))for i,r in enumerate(rows)),query_donor_eligible=sum(x['query_donor_row']is not None for x in plan['rows']))
 return instance,rows,views,plan,report

def main(argv=None):
 a=config.resolve(config.parser().parse_args(argv));common.offline()
 if a.check_args:print(json.dumps(dict(status='PREVIEW_ONLY',task=a.task,checkpoint=str(a.checkpoint),initial=str(a.initial_checkpoint))));return 0
 try:
  instance,_,_,_,report=admission(a);del instance
 except Exception as exc:report=dict(status='FAILED',task=a.task,error=repr(exc),traceback=traceback.format_exc())
 if a.report:util.write(a.report,report)
 print(json.dumps(dict(status=report['status'],task=a.task,error=report.get('error'),report=str(a.report)),ensure_ascii=False));return int(report['status']!='READY_FOR_GPU')
if __name__=='__main__':raise SystemExit(main())
