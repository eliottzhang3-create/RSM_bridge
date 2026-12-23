"""Exact B495/C497/D466 registrations, nine single-GPU tasks, CPU-only A457 reuse."""
import copy,hashlib,json
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_permute_acoustic_eval import registry as new
from samsone356m_direct_s2_loop_variants_eval import registry as legacy
PACKAGE=Path(__file__).resolve().parent;NAME=PACKAGE.name;NAMESPACE=NAME+'_step4264_fp32_v1';ROWS=1000
MODELS={
 'r2_permute':dict(copy.deepcopy(new.MODELS['mesh_l2_permute']),runtime='samsone356m_mesh_permute_acoustic_eval.runtime',key='mesh_l2_permute'),
 'r3_permute':dict(copy.deepcopy(new.MODELS['mesh_l3_b6_permute']),runtime='samsone356m_mesh_permute_acoustic_eval.runtime',key='mesh_l3_b6_permute'),
 'r3_original':dict(copy.deepcopy(legacy.MODELS['mesh_l3_b6']),runtime='samsone356m_direct_s2_loop_variants_eval.runtime',key='mesh_l3_b6')}
AUDIOS=('correct','silence','donor');TASKS={m+'_'+a:(m,a)for m in MODELS for a in AUDIOS}
CANONICAL_PLAN_SHA='ce5920e8d0677ae3eac2dfb2307fbea5731bbe52e8cc5887ad2467158e334788'
BINDINGS=('catalog','prompts','rotations','audio_plan','checkpoint','assets','source','reference')
PRIMARY_REGIONS=('sep1','audio','sep2','question','options','answer','format')
DROP_REGIONS=('options','answer','audio','sep1','sep2')
sha=common.sha;file_sha=common.file_sha
def root():return common.ROOT
def protocol():
 return dict(version=1,models=MODELS,tasks=TASKS,reference='A457 CPU import only',dataset='MMAR1000',seed=1234,dtype='float32',batch_size=1,amp=False,tf32=False,use_cache=False,
  exits='R2:E1=Read(M1,Rf(X2)),E2=Read(M2,Rf(X2)); R3:E1=Read(M1,Rf(X2)),E2=Read(M2,Rf(X3)),E3=Read(M3,Rf(X3)); real Coda29to32+singleFinalNorm',
  views='all K cyclic orders, NOT all factorial permutations; three audios',canonical_audio_plan_sha256=CANONICAL_PLAN_SHA,
  p1='r2_permute/r3_permute correct r00 only; OA2,AO2,OA3,OA23,AO3; last-write regional drops; R3 U2 direct/entry/both removal',
  regions=list(PRIMARY_REGIONS),drop_regions=list(DROP_REGIONS),answer='cue and final readout only; no GT',
  numerical='finite/shape/trace/identity strict; rounding differences recorded with no arbitrary tolerance gate',
  analysis='local only; source-fold calibration; shared normal T for causal factorial interactions; own-fit T and Full-fixed sensitivity; paired source/donor-component bootstrap',
  storage='compact decisions/router statistics/source geometry/selected position routers; no full hidden states/attention/prefix caches in transfer')
def names(model,p1=False):
 loops=MODELS[model]['loops'];out={f'E{i}':dict(exit=i,kind='normal')for i in range(1,loops+1)}
 if not p1 or model=='r3_original':return out
 for edge,loopset in [('OA2',(2,)),('AO2',(2,))]+([('OA3',(3,)),('OA23',(2,3)),('AO3',(3,))]if loops==3 else[]):
  for exit in(range(2,4)if loops==3 and edge in('OA2','AO2')else[loops]):out[f'KO_{edge}/E{exit}']=dict(exit=exit,kind='attention',edge='OA'if edge.startswith('OA')else'AO',loops=list(loopset))
 for r in DROP_REGIONS:out['drop_last_'+r]=dict(exit=loops,kind='region',region=r)
 if loops==3:
  for path in('direct','entry','both'):out['remove_U2_'+path]=dict(exit=3,kind='path',path=path)
 return out
def inventory(task,row):
 model,audio=TASKS[task];out={};k=len(row['choices'])
 for shift in range(k):
  order=list(range(shift,k))+list(range(shift))
  for name,meta in names(model,audio=='correct'and shift==0).items():out[f'r{shift:02d}/'+name]=dict(order=order,audio=audio,shift=shift,**meta)
 return out
def parents(verify=True):
 values=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
 if verify:
  bad=[n for n,h in values.items()if not(root().parent.parent/n).is_file()or hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
  if bad:raise ValueError('protected dependency changed: '+repr(bad))
 return values
def source_identity():
 values={p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()for p in sorted(PACKAGE.iterdir())if p.suffix in('.py','.json','.sh')}
 values['launcher']=hashlib.sha256((PACKAGE.parent/('run_'+NAME+'_3090.sh')).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
 values['dependencies']={n:hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()for n in parents(False)}
 return sha(values)
def parser(submission=False):
 p=common.parser(__doc__);p.set_defaults(checkpoint=None,text_model_dir=str(root()/'samsone356m_eval/assets/smollm2-360m'))
 if submission:p.add_argument('target',choices=('all',*MODELS,*TASKS));p.add_argument('--preflight-only',action='store_true')
 else:p.add_argument('--task',choices=TASKS,required=True)
 p.add_argument('--initial-checkpoint',type=Path,default=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
 p.add_argument('--dataset-dir',type=Path,default=common.REMOTE/'data/MMAR');p.add_argument('--metadata-json',type=Path);p.add_argument('--audio-root',type=Path)
 p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/NAMESPACE)
 p.add_argument('--reference-root',type=Path,default=common.REMOTE/'outputs/RSmol/samsone356m_mesh_region_strength_step4264_fp32_v1')
 p.add_argument('--prior24-root',type=Path,default=common.REMOTE/'outputs/RSmol/samsone356m_mesh_l1424_mechanisms_step4264_fp32_v1')
 p.add_argument('--audio-plan-json',type=Path);p.add_argument('--check-args',action='store_true')
 for key in BINDINGS:p.add_argument('--expected-'+key.replace('_','-')+'-sha256')
 return p
def resolve(a):
 a.variant,a.audio=TASKS[a.task];spec=MODELS[a.variant];a.model=spec['key'];a.dtype='float32';a.benchmark='mmar'
 a.checkpoint=a.checkpoint or common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/'formal/checkpoints/model--step-4264.ckpt'
 a.metadata_json=a.metadata_json or a.dataset_dir/'MMAR-meta.json';a.audio_root=a.audio_root or a.dataset_dir/'mmar-audio'
 for k,v in vars(a).items():
  if isinstance(v,Path):setattr(a,k,v.expanduser().absolute())
 a.output_dir=a.output_root/a.task/spec['run']/'step-4264'
 for p in(a.dataset_dir,a.audio_root,a.checkpoint.parent,a.initial_checkpoint.parent,root(),a.reference_root,a.prior24_root):
  if a.output_root==p or a.output_root.is_relative_to(p)or p.is_relative_to(a.output_root):raise ValueError('output overlaps sources/data/weights')
 return a
def forwarded(a):
 values=['--task',a.task]
 for key in('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','dataset_dir','metadata_json','audio_root','output_root','reference_root','prior24_root','audio_plan_json',*('expected_'+k+'_sha256'for k in BINDINGS)):
  v=getattr(a,key,None)
  if v is not None:values+=['--'+key.replace('_','-'),str(v)]
 return values
