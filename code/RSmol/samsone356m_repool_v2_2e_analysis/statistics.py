"""Source-isolated temperature fitting and paired cluster intervals; no inference."""
import numpy as np

def lse(z):
 m=z.max(-1);return m+np.log(np.exp(z-m[...,None]).sum(-1))

def fit_temperature(z,y,w):
 mask=np.isfinite(z);safe=np.where(mask,z,0.);target=safe[np.arange(len(y)),y];lo,hi=.01,20.
 def gradient(beta):
  x=np.where(mask,beta*safe,-np.inf);x-=x.max(-1,keepdims=True);p=np.exp(x);p/=p.sum(-1,keepdims=True)
  return np.dot(w,(p*safe).sum(-1)-target)
 if len(y)==0:raise ValueError('no temperature training targets')
 if gradient(lo)>=0:return 100.
 if gradient(hi)<=0:return .05
 for _ in range(42):
  mid=(lo+hi)/2
  if gradient(mid)>0:hi=mid
  else:lo=mid
 return 1/((lo+hi)/2)

def temperatures(records,catalog,plan,condition,scope):
 entries=[]
 for q in records:
  i=q['row_index'];r=catalog[i];y=r['gold_slot'];k=len(r['choices'])
  if y is None:continue
  for shift in(range(k)if scope=='balanced'else[0]):
   d=q['decisions'].get(f'r{shift:02d}/'+condition)
   nm=q.get('views',{}).get(f'r{shift:02d}',{}).get('audit',{}).get('interventions',{}).get(condition,{}).get('normmatch',{}).get('defined',[True])
   if d is not None and all(nm):entries.append((i,np.pad(d['content_aligned_logits'],(0,11-k),constant_values=-np.inf),y,1/k if scope=='balanced'else 1))
 if not entries:return np.full(5,np.nan)
 z=np.array([e[1]for e in entries]);y=np.array([e[2]for e in entries]);w=np.array([e[3]for e in entries]);fold=np.array([plan[e[0]]['source_fold']for e in entries])
 return np.array([fit_temperature(z[fold!=f],y[fold!=f],w[fold!=f])if(fold!=f).any()else np.nan for f in range(5)])

def vectors(records,catalog,plan,condition,scope,T,reference_T,n=1000):
 keys=('correct','text_correct','raw_nll','cal_nll','FullT_nll','margin','FullT_margin','confidence','entropy','brier','letter_mass','rank')
 out={k:np.full(n,np.nan)for k in keys}
 for q in records:
  i=q['row_index'];r=catalog[i];k=len(r['choices']);y=r['gold_slot'];values={key:[]for key in keys}
  goldset=[j for j,c in enumerate(r['choices'])if c.strip().lower()==r['answer'].strip().lower()]
  for shift in(range(k)if scope=='balanced'else[0]):
   d=q['decisions'].get(f'r{shift:02d}/'+condition)
   if d is None:continue
   nm=q.get('views',{}).get(f'r{shift:02d}',{}).get('audit',{}).get('interventions',{}).get(condition,{}).get('normmatch',{}).get('defined',[True])
   if not all(nm):continue
   z=np.array(d['content_aligned_logits']);fold=plan[i]['source_fold'];values['correct'].append(float(d['correct']));values['text_correct'].append(float(d['predicted_original_slot']in goldset))
   for name,key in [('confidence','confidence'),('entropy','entropy'),('brier','brier'),('letter_mass','letter_mass'),('rank','correct_rank')]:values[name].append(d[key]if d[key]is not None else np.nan)
   if y is not None:
    for name,t in [('raw_nll',1),('cal_nll',T[fold]),('FullT_nll',reference_T[fold])]:zz=z/t;values[name].append(lse(zz)-zz[y])
    margin=z[y]-np.delete(z,y).max();values['margin'].append(margin);values['FullT_margin'].append(margin/reference_T[fold])
  for key,v in values.items():
   if len(v)and np.isfinite(v).any():out[key][i]=np.nanmean(v)
 return out

class Bootstrap:
 def __init__(self,labels,reps=5000,seed=4264):
  groups,self.inv=np.unique(np.array(labels).astype(str),return_inverse=True);self.g=len(groups)
  self.weights=np.random.default_rng(seed).multinomial(self.g,np.full(self.g,1/self.g),reps).astype(float)
 def draws(self,x):
  x=np.asarray(x,float)
  if x.ndim==1:x=x[:,None]
  sums=np.zeros((self.g,x.shape[1]));count=np.zeros_like(sums);np.add.at(sums,self.inv,np.nan_to_num(x));np.add.at(count,self.inv,np.isfinite(x));den=self.weights@count
  return np.divide(self.weights@sums,den,out=np.full(den.shape,np.nan),where=den>0)
 def effect(self,x):
  a=np.asarray(x)
  if not np.isfinite(a).any():return dict(mean=None,ci_low=None,ci_high=None,n=0)
  draws=self.draws(a)[:,0]
  return dict(mean=float(np.nanmean(a)),ci_low=float(np.nanquantile(draws,.025)),ci_high=float(np.nanquantile(draws,.975)),n=int(np.isfinite(a).sum()))
 def simultaneous(self,x):
  draws=self.draws(x);mean=np.nanmean(x,axis=0);se=np.nanstd(draws,axis=0,ddof=1);valid=se>1e-15
  c=np.nanquantile(np.nanmax(np.abs((draws[:,valid]-mean[valid])/se[valid]),axis=1),.95)if valid.any()else 0.
  return [(mean[i]-c*se[i],mean[i]+c*se[i])for i in range(x.shape[1])]

def order_scores(records,catalog,condition):
 out={k:np.full(1000,np.nan)for k in ('unanimous','all_correct','JS','TV')}
 for q in records:
  i=q['row_index'];k=len(catalog[i]['choices']);dd=[q['decisions'].get(f'r{s:02d}/'+condition)for s in range(k)]
  if any(d is None for d in dd):continue
  p=np.array([d['content_aligned_probabilities']for d in dd]);mean=p.mean(0)
  out['unanimous'][i]=float(len({d['predicted_original_slot']for d in dd})==1);out['all_correct'][i]=float(all(d['correct']for d in dd));out['TV'][i]=np.abs(p-mean).sum(-1).mean()/2
  out['JS'][i]=(p*(np.log(p.clip(1e-300))-np.log(mean.clip(1e-300)))).sum(-1).mean()
 return out

def flip_scores(records,catalog,after,before,scope):
 out={k:np.full(1000,np.nan)for k in ('corrections','degradations','prediction_flips','wrong_to_different_wrong')}
 for q in records:
  i=q['row_index'];k=len(catalog[i]['choices']);values={key:[]for key in out}
  for s in(range(k)if scope=='balanced'else[0]):
   a=q['decisions'].get(f'r{s:02d}/'+after);b=q['decisions'].get(f'r{s:02d}/'+before)
   if a is None or b is None:continue
   changed=a['predicted_original_slot']!=b['predicted_original_slot'];values['corrections'].append(float(a['correct']and not b['correct']));values['degradations'].append(float(b['correct']and not a['correct']));values['prediction_flips'].append(float(changed));values['wrong_to_different_wrong'].append(float(changed and not a['correct']and not b['correct']))
  for key,value in values.items():
   if value:out[key][i]=np.mean(value)
 return out
