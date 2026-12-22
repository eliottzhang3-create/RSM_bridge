"""Six independent single3090 tasks; exact two S2-only MeSH checkpoints."""
import hashlib,json
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_l1424_mechanisms import config as prior24
from samsone356m_mesh_second_loop import config as prior28
PACKAGE=Path(__file__).resolve().parent;NAME=PACKAGE.name;NAMESPACE=NAME+'_step4264_fp32_v1';ROWS=1000
MODELS={
 'l1424':dict(prior24.MODELS['mesh'],stop=24),
 'l1428':dict(prior28.MODELS['s2only'],stop=28,key='mesh')}
TASKS={m+'_'+audio:(m,audio) for m in MODELS for audio in ('correct','silence','donor')}
GRIDS={'l1424':{'options':(0,.5,1,2,4),'answer':(0,.5,1,2,4,8),'options_answer':(0,.5,1,2,4,8)},
 'l1428':{r:(0,.5,1,1.5,2) for r in ('options','answer','options_answer')}}
REGIONS=('options','answer','options_answer','readout')
ROUTERS=prior24.ROUTERS
BINDINGS=(*prior24.BINDINGS,'reuse')
sha=prior24.sha;file_sha=prior24.file_sha
CANONICAL_PLAN_SHA='ce5920e8d0677ae3eac2dfb2307fbea5731bbe52e8cc5887ad2467158e334788'
def root():return common.ROOT
def protocol():
 return dict(version=1,models=MODELS,grids=GRIDS,tasks=TASKS,dataset='MMAR1000',seed=1234,dtype='float32',batch_size=1,
  amp=False,tf32=False,use_cache=False,frontend='unchanged_prior24_CPU_singlethread_native_pipeline',
  intervention='selected=HE+lambda*(HF-HE); unselected=actualHF; lambda0=actualHE; lambda1=actualHF',
  early='all_positions_first_loop_memory_read_with_normal_second_entry_query; NOT_region_lambda0',
  direction='scale_existing_delivered_increment; not_retrain_or_change_router_weights',
  views='all_K_cyclic_rotations_each_question; no_prompt_truncation',audio='correct_silence_duration_matched_donor',
  donor='reuse_canonical_sourcefold_bijection_noGT; same_for_all_models_orders_lambdas',canonical_audio_plan_sha256=CANONICAL_PLAN_SHA,
  answer='native_answer_cue_including_final_readout_space; no_gold_tokens',coda='real_suffix24or28_to32_all_positions_then_one_finalnorm_head',
  numerical='record_only_no_arbitrary_atol_rtol_gate; finite_shape_trace_identity_strict',
  diagnostics='alpha_writer_reader_overlap,raw_Core_value_norm,actual_delta_norm,relative_increment,residual_direction,actual_firstCoda_RMSNorm',
  decision='bare_lowercase_option_letter; not_official_generation_or_sequence_PPL',
  calibration='local_sourcefold_crossfit_per_condition_and_Full_fixed_temperature; no_remote_fitting',
  selection='lambda_curves_exploratory; any_selected_rule_requires_source_heldout_evaluation',analysis='local_workspace_only')
def conditions(variant):
 out={'full':dict(region=None,lambda_value=1),'early':dict(region='all',lambda_value=0)}
 for region,grid in GRIDS[variant].items():
  for value in grid:
   if value!=1:out[f'{region}/lambda_{value:g}']=dict(region=region,lambda_value=value)
 return out
def inventory(task,row):
 variant,audio=TASKS[task];out={};k=len(row['choices'])
 for shift in range(k):
  order=list(range(shift,k))+list(range(shift))
  for name,meta in conditions(variant).items():out[f'r{shift:02d}/'+name]=dict(order=order,audio=audio,shift=shift,**meta)
 return out
def parents(verify=True):
 values=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
 if verify:
  bad=[n for n,h in values.items() if not (root().parent.parent/n).is_file() or hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
  if bad:raise ValueError('protected dependency changed: '+repr(bad))
 return values
def source_identity():
 values={p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(PACKAGE.iterdir()) if p.suffix in ('.py','.json','.sh')}
 values['launcher']=hashlib.sha256((PACKAGE.parent/('run_'+NAME+'_3090.sh')).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
 values['dependencies']={n:hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in parents(False)}
 return sha(values)
def parser(submission=False):
 p=common.parser(__doc__);p.set_defaults(checkpoint=None,text_model_dir=str(root()/'samsone356m_eval/assets/smollm2-360m'))
 if submission:
  p.add_argument('target',choices=('all',*MODELS,*TASKS));p.add_argument('--preflight-only',action='store_true')
 else:p.add_argument('--task',choices=TASKS,required=True)
 p.add_argument('--initial-checkpoint',type=Path,default=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
 p.add_argument('--dataset-dir',type=Path,default=common.REMOTE/'data/MMAR');p.add_argument('--metadata-json',type=Path);p.add_argument('--audio-root',type=Path)
 p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/NAMESPACE)
 p.add_argument('--prior24-root',type=Path,default=common.REMOTE/'outputs/RSmol'/prior24.NAMESPACE)
 p.add_argument('--prior28-root',type=Path,default=common.REMOTE/'outputs/RSmol'/prior28.NAMESPACE)
 p.add_argument('--audio-plan-json',type=Path);p.add_argument('--no-result-reuse',action='store_true')
 p.add_argument('--check-args',action='store_true')
 for key in BINDINGS:p.add_argument('--expected-'+key.replace('_','-')+'-sha256')
 return p
def resolve(a):
 a.variant,a.audio=TASKS[a.task];spec=MODELS[a.variant];a.model=spec['key'];a.dtype='float32';a.benchmark='mmar'
 a.checkpoint=a.checkpoint or common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/'formal/checkpoints/model--step-4264.ckpt'
 a.metadata_json=a.metadata_json or a.dataset_dir/'MMAR-meta.json';a.audio_root=a.audio_root or a.dataset_dir/'mmar-audio'
 for k,v in vars(a).items():
  if isinstance(v,Path):setattr(a,k,v.expanduser().absolute())
 a.output_dir=a.output_root/a.task/spec['run']/'step-4264'
 for p in (a.dataset_dir,a.audio_root,a.checkpoint.parent,a.initial_checkpoint.parent,root(),a.prior24_root,a.prior28_root):
  if a.output_root==p or a.output_root.is_relative_to(p) or p.is_relative_to(a.output_root):raise ValueError('output overlaps prior/source/data/weights')
 return a
def forwarded(a):
 values=['--task',a.task]
 for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','dataset_dir','metadata_json','audio_root','output_root','prior24_root','prior28_root','audio_plan_json',*('expected_'+k+'_sha256' for k in BINDINGS)):
  v=getattr(a,key,None)
  if v is not None:values+=['--'+key.replace('_','-'),str(v)]
 if a.no_result_reuse:values.append('--no-result-reuse')
 return values
