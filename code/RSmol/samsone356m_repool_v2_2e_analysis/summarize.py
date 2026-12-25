"""Compact per-condition scores, FullT/ownT contrasts, OA2 interaction and order."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from samsone_stage1 import common
from . import config,util,storage,statistics as st
from .pack import tasks,directory

def csvfile(path,records):
 if not records:return
 keys=list(dict.fromkeys(k for r in records for k in r))
 with path.open('w',encoding='utf-8-sig',newline='')as f:
  writer=csv.DictWriter(f,keys);writer.writeheader()
  for r in util.clean(records):writer.writerow({k:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list))else v for k,v in r.items()})

def main(argv=None):
 p=argparse.ArgumentParser(__doc__);p.add_argument('target',nargs='?',default='all',choices=config.TARGETS);p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE);p.add_argument('--bootstrap-reps',type=int,default=5000);a=p.parse_args(argv)
 if a.bootstrap_reps<100:raise ValueError('at least100 bootstrap draws')
 selected=tasks(a.target);summary=[];effects=[];order=[];interactions=[];temperatures=[];bindings={}
 for v,b in sorted({config.TASKS[t][:2]for t in selected if config.TASKS[t][0]in config.FAMILIES and config.TASKS[t][2]in ('main','restore')}):
  main_task=f'{v}_{b}_main';d=directory(a.output_root,main_task);cfg,_,records=storage.complete(d,main_task);bindings[main_task]=cfg['binding_hash'];catalog=util.read(d/'input_catalog.json');plan=util.read(d/'plan.json')['rows'];boot=st.Bootstrap([x['dependency_component']for x in plan],a.bootstrap_reps)
  values={};Ts={};family={}
  conditions=list(dict.fromkeys(name.split('/',1)[1]for q in records for name in q['decisions']))
  for scope in ('original','balanced'):
   fullT=st.temperatures(records,catalog,plan,'Full',scope)
   for c in conditions:
    if scope=='balanced'and c not in config.BASE:continue
    T=st.temperatures(records,catalog,plan,c,scope);Ts[c,scope]=T;temperatures.append(dict(model=v,benchmark=b,condition=c,scope=scope,T=T.tolist()))
    value=st.vectors(records,catalog,plan,c,scope,T,fullT);values[c,scope]=value
    summary.append(dict(model=v,benchmark=b,condition=c,scope=scope,**{k:float(np.nanmean(x))for k,x in value.items()},n_accuracy=int(np.isfinite(value['correct']).sum()),n_target=int(np.isfinite(value['raw_nll']).sum())))
   for prefix in ('Shuffle-Gate-','Time-Detail-','Time-Entire-'):
    for suffix in ('','-NormMatched'):
     names=[prefix+str(seed)+suffix for seed in config.SEEDS]
     if all((c,scope)in values for c in names):values[prefix+'Mean'+suffix,scope]={k:np.nanmean([values[c,scope][k]for c in names],axis=0)for k in values[names[0],scope]}
   for suffix in ('','-NormMatched'):
    names=[c for c in conditions if c.startswith('Option-Mismatch-')and c.endswith('-NormMatched')==bool(suffix)]
    if names and scope=='original':values['Option-Mismatch-Mean'+suffix,scope]={k:np.nanmean([values[c,scope][k]for c in names],axis=0)for k in values[names[0],scope]}
   for (c,sc),value in list(values.items()):
    if sc!=scope or c=='Full':continue
    baseline=values['Full',scope]
    for key in ('correct','raw_nll','cal_nll','FullT_nll','margin','FullT_margin','confidence','entropy'):
     sign=1 if key in ('correct','margin','FullT_margin','confidence')else-1;x=(baseline[key]-value[key])*sign
     row=dict(model=v,benchmark=b,panel='main',comparison='Full minus '+c,scope=scope,metric=key,**boot.effect(x))
     if key=='correct'and c in conditions:row.update({k:float(np.nansum(x))for k,x in st.flip_scores(records,catalog,'Full',c,scope).items()})
     effects.append(row)
     if key=='FullT_nll':
      group='RQ1'if c in config.BASE else'Head'if c.startswith('Head-')else'OA2'if'KO-OA2'in c else'Matching'if c.startswith('Option-')else'Timing'if c.startswith('Time-')else'Gate';family.setdefault((scope,group),[]).append((row,x))
   for key in ('correct','FullT_nll','cal_nll','FullT_margin'):
    f=values['Full',scope][key];o=values['RePool-Off',scope][key];e=values['Early',scope][key];sign=1 if key in ('correct','FullT_margin')else-1
    effects.append(dict(model=v,benchmark=b,panel='main',comparison='Off minus Early',scope=scope,metric=key,**boot.effect((o-e)*sign)))
  for (scope,group),items in family.items():
   intervals=boot.simultaneous(np.column_stack([x for _,x in items]))
   for(row,_),(lo,hi)in zip(items,intervals):row.update(family=group,simultaneous_ci_low=lo,simultaneous_ci_high=hi)
  for key in ('correct','FullT_nll','cal_nll','FullT_margin'):
   sign=1 if key in ('correct','FullT_margin')else-1
   x=((values['Full','original'][key]-values['RePool-Off','original'][key])-(values['Full-KO-OA2','original'][key]-values['Off-KO-OA2','original'][key]))*sign
   interactions.append(dict(model=v,benchmark=b,comparison='RePool benefit normalOA minus blockedOA',metric=key,**boot.effect(x)))
  for c in config.BASE:
   for key,x in st.order_scores(records,catalog,c).items():order.append(dict(model=v,benchmark=b,condition=c,metric=key,**boot.effect(x)))
  restore_task=f'{v}_{b}_restore'
  if restore_task in selected:
   rd=directory(a.output_root,restore_task);cfg,_,rr=storage.complete(rd,restore_task);bindings[restore_task]=cfg['binding_hash'];vv={};T=Ts['Full','original']
   for c in config.restore_conditions(v):
    value=st.vectors(rr,catalog,plan,c,'original',T,T);vv[c]=value;summary.append(dict(model=v,benchmark=b,condition=c,scope='restore300',**{k:float(np.nanmean(x))for k,x in value.items()},n_accuracy=int(np.isfinite(value['correct']).sum()),n_target=int(np.isfinite(value['raw_nll']).sum())))
   # Shuffle seeds averaged within question; not counted as independent data.
   if v=='v2c':
    for part in ('Detail','Relevance'):
     for suffix in ('','-NormMatched'):
      names=[f'Shuffle-{part}-{seed}'+suffix for seed in config.SEEDS];vv[f'Shuffle-{part}-Mean'+suffix]={k:np.nanmean([vv[c][k]for c in names],axis=0)for k in vv['Full']}
   family=[]
   for c,value in vv.items():
    if c in ('Full','RePool-Off'):continue
    before='Full'if c.startswith(('Reverse','Shuffle'))else'RePool-Off'
    for key in ('correct','raw_nll','FullT_nll','margin','FullT_margin'):
     sign=1 if key in ('correct','margin','FullT_margin')else-1;x=(value[key]-vv[before][key])*sign;row=dict(model=v,benchmark=b,panel='restore',comparison=c+' minus '+before,scope='restore300',metric=key,**boot.effect(x));effects.append(row)
     if key=='FullT_nll':family.append((row,x))
   intervals=boot.simultaneous(np.column_stack([x for _,x in family]))
   for(row,_),(lo,hi)in zip(family,intervals):row.update(family='Restore',simultaneous_ci_low=lo,simultaneous_ci_high=hi)
  if v=='v2c':
   for key in ('correct','FullT_nll','FullT_margin'):
    sign=1 if key in ('correct','FullT_margin')else-1
    x=(values['Full','original'][key]-values['Detail-Only','original'][key]-values['Relevance-Only','original'][key]+values['RePool-Off','original'][key])*sign
    interactions.append(dict(model=v,benchmark=b,comparison='Detail-Relevance interaction',metric=key,**boot.effect(x)))
  if v=='v2a':
   for suffix in ('','-NormMatched'):
    for key in ('correct','FullT_nll','FullT_margin'):
     sign=1 if key!='FullT_nll'else-1
     x=(values['Time-Entire-Mean'+suffix,'original'][key]-values['Shuffle-Gate-Mean'+suffix,'original'][key]-values['Time-Detail-Mean'+suffix,'original'][key]+values['Full','original'][key])*sign
     interactions.append(dict(model=v,benchmark=b,comparison='Gate-detail time interaction'+suffix,metric=key,**boot.effect(x)))
 folder=a.output_root/'analysis_summary'/a.target;folder.mkdir(parents=True,exist_ok=True)
 util.write(folder/'statistics.json',dict(summary=summary,effects=effects,order=order,interactions=interactions,temperatures=temperatures,bootstrap_reps=a.bootstrap_reps,training_seed_uncertainty=False,FullT_primary=True,input_bindings=bindings))
 for name,rows in [('summary',summary),('paired_effects',effects),('order',order),('interactions',interactions),('temperatures',temperatures)]:csvfile(folder/(name+'.csv'),rows)
 print(json.dumps(dict(status='PASS',output=str(folder),summary_rows=len(summary),paired_rows=len(effects))));return 0
if __name__=='__main__':raise SystemExit(main())
