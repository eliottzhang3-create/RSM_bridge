"""Exact model/task registrations; dependency-light submission protocol."""
import hashlib
import json
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
NAME=PACKAGE.name
NAMESPACE=NAME+'_step4264_fp32_v1'
ROWS=1000
CORE=tuple(range(13,24));CODA=tuple(range(24,32))
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
TASKS={'joint_mesh':('mesh','joint'),'joint_baseline':('baseline','joint'),
       'sep':('mesh','sep'),'path':('mesh','path'),'coda':('mesh','coda')}
MODELS={
 'mesh':dict(schema=483,stage='MESH_L14_24_DIRECT_S2',
    route='samsone356m_mesh_l14_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1',
    run='formal_20261222_010910036951267',runtime='samsone356m_stage2_six_variants_eval.runtime',key='mesh_l14_24',
    schedule=tuple(range(13))+CORE*2+CODA),
 'baseline':dict(schema=467,stage='NONLOOP_STAGE2_FROM_RELEASED',
    route='samsone356m_nonloop_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1',
    run='formal_20261221_012053510351756',runtime='samsone356m_direct_s2_ablation_eval.runtime',key='nonloop',schedule=tuple(range(32)))}
BINDINGS=('catalog','prompts','rotations','audio_plan','checkpoint','assets','source')
REGIONS=('audio','question','options','answer','sep1','sep2','format')
ATTN={'options_audio':('options',('audio',)), 'answer_audio':('answer',('audio',)),
      'answer_options':('answer',('options',))}
LAMBDAS=(.25,.5,2.)

sha=common.sha
file_sha=common.file_sha
def root():return common.ROOT
def protocol():
 return dict(version=1,models=MODELS,tasks=TASKS,dataset='MMAR1000',seed=1234,
  dtype='float32',batch_size=1,amp=False,tf32=False,use_cache=False,lm_device='single3090',frontend_device='cpu_singlethread',
  early='first_loop_memory; final_read_query=normal_second_loop_entry; full8layer_coda',
  region_groups=REGIONS,readout='last_prompt_space_belongs_to_answer; no_gold_input',
  audio='SoundFile_FP32_per_channel16k_mono_first30s_rightpad480000_Whisper50',
  silence='zero_processed_waveform_preserve_recipient_valid_mask; real_encoder_projector',
  joint='correct_silence_duration_matched_donor × all_K_cyclic_orders × Full_Early_mesh_or_native_baseline',
  donor='deterministic_source_fold_local_bijection; different_source_and_encoded_audio; duration_cost; no_GT_or_logits',
  sep='preCoda_delta_replacement; recipient_Early_anchor_fixed; raw_and_recipient_delta_norm_matched_donors',
  sep_scaling=[0,.25,.5,1,2],path_boundary='after_second_Core_before_write',path_mid='after_physical_L18',
  mediation='OptionsAudio_block_all_second_Core; 2x2_mid_Options_patch_by_late_AnswerOptions_block_L19to24',
  coda='residual_after_complete_block_before_finalnorm; local_patch_then_real_suffix',
  coda_edges='Answer_queries_to_Audio_Options_SEP2_in_L25to28_or_L29to32; both_Early_and_Full',
  metrics='bare_lowercase_original_letter_diagnostics; empty_duplicate_slots_retained; not_official_generation',
  gold='unique_strip_lower_exact; unmapped_wrong_for1000accuracy_probability_metrics_unavailable',
  model_training='NOT_RUN',analysis='local_workspace_only')

def inventory(task,row):
 model,panel=TASKS[task];out={}
 def add(name,**meta):out[name]=dict(order=list(range(len(row['choices']))),**meta)
 if panel=='joint':
  for audio in ('correct','silence','donor'):
   for shift in range(len(row['choices'])):
    order=list(range(shift,len(row['choices'])))+list(range(shift))
    for exit in (('full','early') if model=='mesh' else ('native',)):
     out[f'{audio}/r{shift:02d}/{exit}']=dict(order=order,audio=audio,exit=exit)
  return out
 for name in ('full','early'):add(name)
 if panel=='sep':
  for r in ('audio','question','options','answer','sep','sep1','sep2','format'):add('drop_'+r)
  for edge in ATTN:add('attn_'+edge)
  for donor in ('silence','other'):
   for norm in ('raw','matched'):add('sep2_'+donor+'_'+norm)
  for r in ('sep1','sep2'):
   for lam in LAMBDAS:add(f'{r}_scale_{lam:g}')
  add('self_sep2');add('cross_sep1')
 elif panel=='path':
  add('damaged')
  for r in ('options','answer','options_answer','other','audio','question','sep1','sep2','format','all'):
   add('restore_end_'+r)
  add('self_end');add('restore_mid_options');add('restore_mid_options_normmatched')
  add('damaged_late_AO');add('restore_mid_options_late_AO');add('restore_mid_options_normmatched_late_AO')
  add('normal_late_AO')
 elif panel=='coda':
  add('damaged')
  for base in ('early','damaged'):
   for layer in range(24,33):add(f'{base}_readout_L{layer}')
   for layer in (24,28):
    for r in ('options','answer','sep2'):add(f'{base}_{r}_L{layer}')
  for block in ('25_28','29_32'):
   for base in ('early','full'):add(f'block_{block}_{base}')
  add('self_coda');add('all_coda_L28')
 return out

def parents(verify=True):
 values=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
 if verify:
  bad=[n for n,h in values.items() if not (root().parent.parent/n).is_file() or hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
  if bad:raise ValueError('protected dependency changed: '+repr(bad))
 return values
def source_identity():
 values={p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(PACKAGE.iterdir()) if p.suffix in ('.py','.json','.sh')}
 launcher=PACKAGE.parent/('run_'+NAME+'_3090.sh')
 values['launcher']=hashlib.sha256(launcher.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
 values['dependencies']={n:hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in parents(False)}
 return sha(values)
def parser(submission=False):
 p=common.parser(__doc__);p.set_defaults(checkpoint=None,text_model_dir=str(root()/'samsone356m_eval/assets/smollm2-360m'))
 if submission:
  p.add_argument('target',choices=('all','mesh','baseline',*TASKS));p.add_argument('--preflight-only',action='store_true')
 else:p.add_argument('--task',choices=TASKS,required=True)
 p.add_argument('--initial-checkpoint',type=Path,default=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
 p.add_argument('--dataset-dir',type=Path,default=common.REMOTE/'data/MMAR')
 p.add_argument('--metadata-json',type=Path);p.add_argument('--audio-root',type=Path)
 p.add_argument('--audio-plan-json',type=Path,help='sealed prepared plan; normally set by submitter')
 p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/NAMESPACE)
 p.add_argument('--check-args',action='store_true')
 for k in BINDINGS:p.add_argument('--expected-'+k.replace('_','-')+'-sha256')
 return p
def resolve(a):
 a.variant,a.panel=TASKS[a.task];s=MODELS[a.variant];a.model=s['key']
 a.checkpoint=a.checkpoint or common.REMOTE/'outputs/RSmol'/s['route']/s['run']/'formal/checkpoints/model--step-4264.ckpt'
 a.metadata_json=a.metadata_json or a.dataset_dir/'MMAR-meta.json';a.audio_root=a.audio_root or a.dataset_dir/'mmar-audio'
 for k,v in vars(a).items():
  if isinstance(v,Path):setattr(a,k,v.expanduser().absolute())
 a.output_dir=a.output_root/a.task/s['run']/'step-4264';a.dtype='float32';a.benchmark='mmar'
 for p in (a.dataset_dir,a.audio_root,a.checkpoint.parent,a.initial_checkpoint.parent,root()):
  if a.output_root==p or a.output_root.is_relative_to(p) or p.is_relative_to(a.output_root):raise ValueError('output root overlaps protected source/data/weights')
 return a
def forwarded(a):
 v=['--task',a.task]
 for k in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','dataset_dir','metadata_json','audio_root','audio_plan_json','output_root',*('expected_'+n+'_sha256' for n in BINDINGS)):
  value=getattr(a,k,None)
  if value is not None:v+=['--'+k.replace('_','-'),str(value)]
 return v
