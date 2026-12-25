"""Paired attribution, competition, selected cases and A2E/A4E comparisons."""
import argparse,json
from pathlib import Path
import numpy as np
from samsone_stage1 import common
from . import config,util,storage,statistics as st
from .pack import directory

def aligned(root,task,expected=None):
 d=directory(root,task);cfg,report,records=storage.complete(d,task);cat=util.read(d/'input_catalog.json');plan=util.read(d/'plan.json')['rows']
 if expected is not None:
  if cfg['bindings']['catalog']!=expected['bindings']['catalog']or cfg['bindings']['views']!=expected['bindings']['views']or cfg['bindings']['plan']!=expected['bindings']['plan']:raise ValueError('cross-model/epoch inputs or donor plan differ')
 return cfg,cat,plan,records

def decomposition(ae,ao,af,me,mf):
 first=ae-me;second=(ao-ae)-(mf-me);branch=af-ao;total=af-mf
 residual=total-first-second-branch
 if np.isfinite(residual).any()and np.nanmax(np.abs(residual))>1e-10:raise ValueError('attribution identity failed')
 return dict(early_exit=first,no_branch_second_round=second,inference_RePool=branch,total=total)

def training_decomposition(f2,o2,f4,o4):
 return dict(retained_off=o4-o2,branch_marginal_change=(f4-o4)-(f2-o2),total=f4-f2)

def all_scores(records,cat,plan,scope,conditions,fullT=None):
 reference=st.temperatures(records,cat,plan,'Full',scope)if fullT is None else fullT
 result={}
 for c in conditions:
  own=st.temperatures(records,cat,plan,c,scope)
  result[c]=st.vectors(records,cat,plan,c,scope,own,reference)
 return result,reference

def fixed_competition(a,cat,other=None,scope='original'):
 """Competitors always come from 2E Early/Off, including all 4E contrasts."""
 n=len(cat);outputs={};mapping=[];other={q['row_index']:q for q in(other or a)}
 for anchor in ('Early','RePool-Off'):
  values={k:np.full(n,np.nan)for k in ('Full_minus_Off','Donor_minus_Off','Full_minus_Donor')}
  for q in a:
   i=q['row_index'];r=cat[i];y=r['gold_slot'];k=len(r['choices']);acc={x:[]for x in values}
   if y is None:continue
   for shift in(range(k)if scope=='balanced'else[0]):
    prefix=f'r{shift:02d}/';z=np.array(q['decisions'][prefix+anchor]['content_aligned_logits'],dtype=float);z[y]=-np.inf;c=int(z.argmax())
    supplied=other[i]['decisions'];m={name:np.array(supplied[prefix+name]['content_aligned_logits'])for name in ('Full','RePool-Off','RePool-Donor')}
    margin={name:float(v[y]-v[c])for name,v in m.items()}
    acc['Full_minus_Off'].append(margin['Full']-margin['RePool-Off']);acc['Donor_minus_Off'].append(margin['RePool-Donor']-margin['RePool-Off']);acc['Full_minus_Donor'].append(margin['Full']-margin['RePool-Donor'])
    mapping.append(dict(row_index=i,shift=shift,anchor_2e=anchor,gold=y,competitor_original_slot=c))
   for key,value in acc.items():values[key][i]=np.mean(value)if value else np.nan
  outputs[anchor]=values
 return outputs,mapping

def groups(records,cat):
 margins=np.full(len(cat),np.nan);rank=np.full(len(cat),np.nan)
 for q in records:
  i=q['row_index'];d=q['decisions']['r00/Early'];z=np.sort(d['content_aligned_logits']);margins[i]=z[-1]-z[-2];rank[i]=d['correct_rank']if d['correct_rank']is not None else np.nan
 cuts=np.quantile(margins[np.isfinite(margins)],[.2,.4,.6,.8]);bins=np.searchsorted(cuts,margins,side='right')
 return bins,cuts,rank

def bin_results(model,early,result,bins,boot):
 out=[]
 for b in range(5):
  selected=bins==b;wrong=early['correct']==0;right=early['correct']==1;corr=selected&wrong;damage=selected&right
  net=result['correct']-early['correct']
  row=dict(model=model,bin=b+1,n=int(selected.sum()),early_wrong=int(corr.sum()),early_right=int(damage.sum()),
   corrections=float(np.nansum(np.where(corr,result['correct'],np.nan))),degradations=float(np.nansum(np.where(damage,1-result['correct'],np.nan))),
   correction_rate=float(np.nanmean(result['correct'][corr]))if corr.any()else None,
   degradation_rate=float(np.nanmean(1-result['correct'][damage]))if damage.any()else None,
   accuracy=float(np.nanmean(result['correct'][selected]))if selected.any()else None,
   net_accuracy_change=boot.effect(np.where(selected,net,np.nan)))
  out.append(row)
 return out

def cases(a,m,cat):
 mm={r['row_index']:r for r in m};out=[];counts={name:0 for name in ('Mwrong_Acorrect','Mcorrect_Awrong','both_correct','both_wrong')}
 for q in a:
  i=q['row_index'];aa=q['decisions'];md=mm[i]['decisions']['r00/Full'];af=aa['r00/Full'];mc=md['correct'];ac=af['correct']
  group='both_correct'if mc and ac else'Mwrong_Acorrect'if ac else'Mcorrect_Awrong'if mc else'both_wrong';counts[group]+=1
  if group!='Mwrong_Acorrect':continue
  gate=[aa[f'r00/Shuffle-Gate-{seed}']['correct']for seed in config.SEEDS]
  out.append(dict(row_index=i,id=cat[i]['id'],group=group,early_correct=aa['r00/Early']['correct'],off_reverts_to_error=not aa['r00/RePool-Off']['correct'],donor_reverts_to_error=not aa['r00/RePool-Donor']['correct'],
   shuffle_gate_error_count=sum(not x for x in gate),shuffle_trials=len(gate),full_correct_rotations=sum(aa[f'r{s:02d}/Full']['correct']for s in range(len(cat[i]['choices']))),rotations=len(cat[i]['choices'])))
 return counts,out

def fusion_rows(records,benchmark,epoch):
 rows=[]
 for q in records:
  for view,v in q['views'].items():
   for seg,info in enumerate(v['audit'].get('fusion_content_alignment',[])):
    if info is None:continue
    for r in info['regions']:
     rows.append(dict(benchmark=benchmark,epoch=epoch,row_index=q['row_index'],view=view,segment=seg,display_region=r['display_region'],original_content_region=r['original_content_region'],query_tokens=r['query_tokens'],beta_mean=r['beta_mean'],KL_mean=info['KL_to_prior']['mean'],gate_std=info['gate_std']))
 return rows

def analyse(root,benchmark,reps=5000,require_longitudinal=True):
 cfg,cat,plan,a=aligned(root,f'v2a_{benchmark}_main');mc,_,_,m=aligned(root,f'mesh_{benchmark}_reference',cfg)
 boot=st.Bootstrap([p['dependency_component']for p in plan],reps);bindings={f'v2a_{benchmark}_main':cfg['binding_hash'],f'mesh_{benchmark}_reference':mc['binding_hash']}
 tables=[];effects=[];decompositions=[];competition=[];binsout=[];temperatures=[];order=[];longitudinal=[];anchor_rows=[];diagnostics=[]
 a4=None
 try:
  cfg4,_,_,a4=aligned(root,f'v2a_{benchmark}_longitudinal',cfg);bindings[f'v2a_{benchmark}_longitudinal']=cfg4['binding_hash']
 except FileNotFoundError:
  if require_longitudinal:raise
 for scope in ('original','balanced'):
  av,ta=all_scores(a,cat,plan,scope,('Early','RePool-Off','Full','RePool-Donor'));mv,tm=all_scores(m,cat,plan,scope,('Early','Full'))
  for model,values,T in [('MeSH',mv,tm),('V2A_2E',av,ta)]:
   temperatures.append(dict(model=model,scope=scope,Full_T=T.tolist()))
   for c,s in values.items():tables.append(dict(benchmark=benchmark,model=model,condition=c,scope=scope,n=int(np.isfinite(s['correct']).sum()),accuracy=float(np.nanmean(s['correct'])),raw_nll=float(np.nanmean(s['raw_nll'])),calibrated_nll=float(np.nanmean(s['FullT_nll'])),ownT_nll=float(np.nanmean(s['cal_nll'])),correct_margin=float(np.nanmean(s['margin'])),calibrated_margin=float(np.nanmean(s['FullT_margin']))))
  for metric,sign in [('correct',1),('raw_nll',-1),('FullT_nll',-1)]:
   parts=decomposition(*(sign*x for x in(av['Early'][metric],av['RePool-Off'][metric],av['Full'][metric],mv['Early'][metric],mv['Full'][metric])))
   for term,x in parts.items():decompositions.append(dict(benchmark=benchmark,scope=scope,metric=metric,term=term,**boot.effect(x)))
  for model,records in [('MeSH',m),('V2A_2E',a)]:
   for c in ('Early','Full'):
    for metric,x in st.order_scores(records,cat,c).items():order.append(dict(benchmark=benchmark,model=model,condition=c,metric=metric,**boot.effect(x)))
  comp,anchors=fixed_competition(a,cat,scope=scope);anchor_rows.extend(dict(x,scope=scope)for x in anchors)
  rowT=np.array([ta[p['source_fold']]for p in plan])
  for anchor,vs in comp.items():
   for metric,x in vs.items():
    competition.append(dict(benchmark=benchmark,epoch=2,scope=scope,anchor=anchor,metric=metric,**boot.effect(x)))
    competition.append(dict(benchmark=benchmark,epoch=2,scope=scope,anchor=anchor,metric=metric+'_T2',**boot.effect(x/rowT)))
  if scope=='original':
   binid,cuts,rank=groups(a,cat);common=(av['Early']['correct']==0)&(mv['Early']['correct']==0)
   for label,early,res in [('MeSH_Full',mv['Early'],mv['Full']),('A_Off',av['Early'],av['RePool-Off']),('A_Full',av['Early'],av['Full']),('A_Donor',av['Early'],av['RePool-Donor'])]:
    binsout.extend(dict(x,benchmark=benchmark,scheme='shared_A2E_Early',cuts=cuts.tolist())for x in bin_results(label,early,res,binid,boot))
    effects.append(dict(benchmark=benchmark,scope='both_Early_wrong',comparison=label,metric='correction_rate',**boot.effect(np.where(common,res['correct'],np.nan))))
   for model,rr,early,res in [('MeSH',m,mv['Early'],mv['Full']),('A',a,av['Early'],av['Full'])]:
    ownbin,owncuts,_=groups(rr,cat);binsout.extend(dict(x,benchmark=benchmark,scheme='own_Early',cuts=owncuts.tolist())for x in bin_results(model,early,res,ownbin,boot))
   for rankid in range(1,12):
    selected=rank==rankid
    for c in av:effects.append(dict(benchmark=benchmark,scope='A_Early_rank_'+str(rankid),comparison=c,metric='accuracy',**boot.effect(np.where(selected,av[c]['correct'],np.nan))))
  if a4 is not None:
   v4,t4=all_scores(a4,cat,plan,scope,('Early','RePool-Off','Full','RePool-Donor'),ta)
   own4=st.temperatures(a4,cat,plan,'Full',scope);temperatures.append(dict(model='V2A_4E',scope=scope,Full_T=own4.tolist(),fixed_primary_T=ta.tolist()))
   for c,s in v4.items():
    independent=st.vectors(a4,cat,plan,c,scope,own4,own4)
    tables.append(dict(benchmark=benchmark,model='V2A_4E',condition=c,scope=scope,n=int(np.isfinite(s['correct']).sum()),accuracy=float(np.nanmean(s['correct'])),raw_nll=float(np.nanmean(s['raw_nll'])),calibrated_nll=float(np.nanmean(s['FullT_nll'])),ownT_nll=float(np.nanmean(s['cal_nll'])),epoch_FullT_nll=float(np.nanmean(independent['FullT_nll'])),correct_margin=float(np.nanmean(s['margin'])),calibrated_margin=float(np.nanmean(s['FullT_margin']))))
   for metric,sign in [('correct',1),('raw_nll',-1),('FullT_nll',-1)]:
    parts=training_decomposition(*(sign*x for x in(av['Full'][metric],av['RePool-Off'][metric],v4['Full'][metric],v4['RePool-Off'][metric])))
    for term,x in parts.items():longitudinal.append(dict(benchmark=benchmark,scope=scope,metric=metric,term=term,**boot.effect(x)))
    for c in v4:effects.append(dict(benchmark=benchmark,scope=scope,comparison='4E minus2E '+c,metric=metric,**boot.effect(sign*(v4[c][metric]-av[c][metric]))))
   c4,_=fixed_competition(a,cat,a4,scope)
   for anchor,vs in c4.items():
    for metric,x in vs.items():
     competition.append(dict(benchmark=benchmark,epoch=4,scope=scope,anchor=anchor,metric=metric,**boot.effect(x)))
     competition.append(dict(benchmark=benchmark,epoch='4minus2',scope=scope,anchor=anchor,metric=metric,**boot.effect(x-comp[anchor][metric])))
     competition.append(dict(benchmark=benchmark,epoch=4,scope=scope,anchor=anchor,metric=metric+'_T2',**boot.effect(x/rowT)))
     competition.append(dict(benchmark=benchmark,epoch='4minus2',scope=scope,anchor=anchor,metric=metric+'_T2',**boot.effect((x-comp[anchor][metric])/rowT)))
   for c in ('Early','Full','RePool-Off','RePool-Donor'):
    for metric,x in st.order_scores(a4,cat,c).items():order.append(dict(benchmark=benchmark,model='V2A_4E',condition=c,metric=metric,**boot.effect(x)))
 counts,selected_cases=cases(a,m,cat)
 for epoch,rr in [(2,a),*([(4,a4)]if a4 is not None else[])]:
  for q in rr:
   au=q['views']['r00']['audit'];diagnostics.append(dict(epoch=epoch,row_index=q['row_index'],branch=au.get('branch'),projector_output_offsets=au.get('projector_output_offsets'),layers=au.get('layers'),read_overlap=au.get('read_overlap')))
 return dict(benchmark=benchmark,tables=tables,effects=effects,decomposition=decompositions,training_decomposition=longitudinal,competition=competition,difficulty=binsout,temperatures=temperatures,order=order,
  selected_case_groups=counts,selected_cases_descriptive_only=selected_cases,competitor_anchors=anchor_rows,fusion=fusion_rows(a,benchmark,2),mechanisms=diagnostics,input_bindings=bindings,
  calibration='model Full T shared across exits; longitudinal main freezes2EFull T, independent4E calibration auxiliary',training_seed_uncertainty=False,bootstrap_reps=reps)

def main(argv=None):
 from .summarize import csvfile
 p=argparse.ArgumentParser(__doc__);p.add_argument('benchmark',choices=('all','mmar','mmau'),default='all',nargs='?');p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE);p.add_argument('--bootstrap-reps',type=int,default=5000);p.add_argument('--without-4e',action='store_true');a=p.parse_args(argv)
 if a.bootstrap_reps<100:raise ValueError('at least100 bootstrap draws')
 reports=[analyse(a.output_root,b,a.bootstrap_reps,not a.without_4e)for b in (('mmar','mmau')if a.benchmark=='all'else(a.benchmark,))]
 folder=a.output_root/'cross_analysis'/a.benchmark;folder.mkdir(parents=True,exist_ok=True);bindings={k:v for d in reports for k,v in d['input_bindings'].items()}
 util.write(folder/'statistics.json',dict(reports=reports,input_bindings=bindings,protocol=config.protocol()))
 for key in ('tables','effects','decomposition','training_decomposition','competition','difficulty','temperatures','order','selected_cases_descriptive_only','competitor_anchors','fusion'):
  csvfile(folder/(key+'.csv'),[dict(row,benchmark=d['benchmark'])for d in reports for row in d[key]])
 print(json.dumps(dict(status='PASS',output=str(folder),benchmarks=[d['benchmark']for d in reports])));return 0

if __name__=='__main__':raise SystemExit(main())
