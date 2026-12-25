"""Exact 2E main/restore, A-4E longitudinal and schema495 reference identities."""
import argparse,copy,hashlib,json
from pathlib import Path
from samsone_stage1 import common

NAME=__package__;PACKAGE=Path(__file__).resolve().parent
NAMESPACE=NAME+'_step4264_fp32_v2'
TASKS={f'{v}_{b}_{panel}':(v,b,panel)for v in ('v2a','v2b','v2c')for b in ('mmar','mmau')for panel in ('main','restore')}
TASKS.update({f'v2a_{b}_longitudinal':('v2a',b,'longitudinal')for b in ('mmar','mmau')})
TASKS.update({f'mesh_{b}_reference':('mesh',b,'reference')for b in ('mmar','mmau')})
TARGETS=('all','main','restore','longitudinal','reference','v2a','v2b','v2c','mesh','mmar','mmau',*TASKS)
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
REGIONS=('audio','question','option_body','answer','option_label','sep1','sep2','format','readout')
LAYERS=(18,22,25,28);SEEDS=(1701,2903,4517)
FAMILIES={'v2a':('samsone356m_joint4_v2a_init214_eval','v2a_init214_step8528'),
 'v2b':('samsone356m_joint4_v2bc_eval','v2b_step8528'),'v2c':('samsone356m_joint4_v2bc_eval','v2c_step8528')}
BASE=('Early','Full','RePool-Off','RePool-Donor','RePool-Coarse','Query-Donor')

def registration(v,step=4264):
 if v=='mesh':
  family='samsone356m_mesh_permute_acoustic_eval';key='mesh_l2_permute'
  registry=__import__(family+'.registry',fromlist=['MODELS'])
  return dict(copy.deepcopy(registry.MODELS[key]),step=4264,runtime=family+'.runtime',runtime_key=key)
 family,key=FAMILIES[v];registry=__import__(family+'.registry',fromlist=['MODELS'])
 key=key.replace('step8528','step'+str(step))
 return dict(copy.deepcopy(registry.MODELS[key]),runtime=family+'.runtime',runtime_key=key)

def task_spec(task):
 v,_,panel=TASKS[task]
 return registration(v,8528 if panel=='longitudinal'else 4264)

def paired_conditions(option_count):
 return [f'Option-Mismatch-{i}{suffix}'for i in range(1,option_count)for suffix in ('','-NormMatched')]+(['Option-Joint-1']if option_count>=2 else[])

def temporal_conditions():
 return [f'Time-{part}-{seed}{suffix}'for part in ('Detail','Entire')for seed in SEEDS for suffix in ('','-NormMatched')]

def main_conditions(v,shift,eligible,option_count=4,panel='main'):
 if panel=='reference':return ['Early','Full']
 if panel=='longitudinal':return ['Early','Full','RePool-Off','RePool-Donor']
 names=list(BASE if eligible else BASE[:-1])
 if shift:return names
 names+=['Fixed-Fusion','Fixed-Fusion-Frozen-Gate','Mean-Gate','Unit-Gate']
 names += [f'Shuffle-Gate-{seed}{suffix}'for seed in SEEDS for suffix in ('','-NormMatched')]
 names += ['Mean-Gate-NormMatched','Unit-Gate-NormMatched','Full-KO-OA2','Off-KO-OA2']
 if v=='v2b':names+=['Head-Mean','Head-Mean-NormMatched',*[f'Head-Swap-{s}{suffix}'for s in (1,2,3)for suffix in ('','-NormMatched')]]
 if v=='v2c':names+=['Detail-Only','Relevance-Only']
 if v=='v2a':names+=paired_conditions(option_count)+temporal_conditions()
 return names

def restore_conditions(v):
 names=['Full','RePool-Off']
 names += [f'Restore-L{l}-{r}'for l in LAYERS for r in ('audio','option_body','answer','all')]
 names += [f'Restore-L{l}-options_answer'for l in (22,28)]
 names += [f'Reverse-L22-{r}'for r in ('audio','option_body','answer')]
 names+=['Self-L18']
 if v=='v2c':names += [f'Shuffle-{part}-{seed}{suffix}'for part in ('Detail','Relevance')for seed in SEEDS for suffix in ('','-NormMatched')]
 return names

def inventory(task,row,plan):
 v,b,panel=TASKS[task]
 if panel=='restore':return ['r00/'+c for c in restore_conditions(v)]
 return [f'r{s:02d}/'+c for s in range(len(row['choices']))for c in main_conditions(v,s,plan['query_donor_row']is not None,len(query_support(row)),panel)]

def query_support(row):
 # Exactly the nonempty option support used by the native ASCII query builder.
 from .data import query_support as support
 return [i for i in support(row)if i>=0]

def protocol():
 return dict(version=2,models={v:registration(v)for v in (*FAMILIES,'mesh')},longitudinal_model=registration('v2a',8528),datasets=['MMAR1000','MMAU_test_mini1000'],
  step=4264,longitudinal_step=8528,FP32=True,batch=1,amp=False,tf32=False,use_cache=False,seed=1234,
  option_pairing='A: all K_active-1 cyclic mismatches of option retrievals; question/beta/gate fixed; joint1 actual suffix; all joint mappings branch parity; normmatched companions',
  temporal='A: same three stratified window maps as ShuffleGate; shuffle post-P2 ungated detail or entire gated residual; raw and normmatched',
  reference='schema495 step4264 Early/Full; exact-byte/BPE/prefix/weights legacy import, missing views only recomputed; no generating/scoring mix',
  decomposition='rowwise AFull-MFull=(AEarly-MEarly)+[(AOff-AEarly)-(MFull-MEarly)]+(AFull-AOff); all questions inference, outcome-selected cases descriptive',
  exits='Early=Read(M1,Rf(originalX2)); Off runs Core2 without added residual; actual Coda29..32 and one FinalNorm',
  repool_donor='only branch raw/mask/native average replaced; donor P2(new)-P2(native); native target50 and original X2/routers unchanged',
  coarse='within original30-frame windows, consecutive3 valid-frame mean repeated; native average and mask unchanged; preserve window-key mean',
  query_donor='same target audio + donor question/options first pass; transplant branch Query only, no target replacement or gold',
  fixed_fusion='force_prior semantics; companion freezes normal Gate to isolate beta',
  gate='mean over active windows per segment; unit gate1; Shuffle within same valid-frame-count stratum;3 fixed seeds shared across views/models',
  normmatch='per-segment Frobenius norm of final added residual; undefined near-zero intervention recorded, never inflated',
  head='B: replace postfusion head attention only; V/O and normal Gate fixed; three cyclic mismatches; O-space Gram',
  c='separate detail/relevance; uniform only disables detail; Mean/Unit Gate also nulls centered relevance',
  layers=['Core2-L14-input','L18','L22','L25','L28','FinalRead','L32-preNorm','FinalNorm'],
  region_masks='actual native BPE; answer cue includes final readout, never ground truth',
  patch='Off->Full region at L18/22/25/28 outputs; resume next block; original memory/router preserved',
  restore_subset=300,subset='gold/model-blind source-first stratified; same across three models',
  views='RQ1 allK cyclic shifts; all other mechanisms original only; question equal weight',
  transfer='decisions/router+gate+layer compact diagnostics only; no raw/audio/prefix/hidden/weights',
  statistics='source+audio/query donor components fivefold calibration; FullT primary; ownT auxiliary; paired cluster bootstrap5000; simultaneous within predefined families')

def parser(submit=False):
 p=argparse.ArgumentParser(__doc__)
 if submit:p.add_argument('target',nargs='?',default='main',choices=TARGETS);p.add_argument('--preflight-only',action='store_true')
 else:p.add_argument('--task',choices=TASKS,required=True)
 for key in ('checkpoint','initial-checkpoint','dataset-dir','metadata-json','audio-root','parquet','evaluation-script','plan-json','output-root','report','legacy-results-dir','legacy-4e-root','frontend-cache-root'):
  p.add_argument('--'+key,type=Path)
 p.add_argument('--text-model-dir',default=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
 p.add_argument('--whisper-dir',default=str(common.WHISPER_CONFIG_DIR))
 p.add_argument('--check-args',action='store_true');p.add_argument('--smoke-rows',type=int,default=0)
 p.add_argument('--expected-binding');return p

def resolve(a):
 a.variant,a.benchmark,a.panel=TASKS[a.task];spec=task_spec(a.task);a.model=spec['runtime_key'];a.dtype='float32'
 registry=__import__(spec['runtime'].rsplit('.',1)[0]+'.registry',fromlist=['INITIAL'])
 a.checkpoint=a.checkpoint or registry.checkpoint(a.model)
 a.initial_checkpoint=a.initial_checkpoint or (registry.INITIAL if a.variant=='v2a'else registry.RELEASED)
 a.output_root=a.output_root or common.REMOTE/'outputs/RSmol'/NAMESPACE
 a.dataset_dir=a.dataset_dir or common.REMOTE/'data'/('MMAR'if a.benchmark=='mmar'else'MMAU_test_mini')
 a.metadata_json=a.metadata_json or a.dataset_dir/('MMAR-meta.json'if a.benchmark=='mmar'else'mmau-test-mini.json')
 a.audio_root=a.audio_root or a.dataset_dir/('mmar-audio'if a.benchmark=='mmar'else'test-mini-audios')
 a.parquet=(a.parquet or a.dataset_dir/'test_mini.parquet')if a.benchmark=='mmau'else None
 a.evaluation_script=a.evaluation_script or a.dataset_dir/('code/evaluation.py'if a.benchmark=='mmar'else'evaluation.py')
 if not 0<=a.smoke_rows<=5:raise ValueError('smoke rows must be0 or1..5')
 for k,v in vars(a).items():
  if isinstance(v,Path):setattr(a,k,v.expanduser().absolute())
 initial_protected=a.initial_checkpoint.parent.parent.parent if a.variant=='v2a'else a.initial_checkpoint.parent
 for source in (a.checkpoint.parent.parent.parent,initial_protected,a.dataset_dir,a.audio_root,common.ROOT):
  if a.output_root==source or a.output_root.is_relative_to(source)or source.is_relative_to(a.output_root):raise ValueError('output overlaps code/data/model run: '+str(source))
 root=a.output_root/(f'_smoke_{a.smoke_rows}'if a.smoke_rows else'formal')
 a.output_dir=root/a.task/spec['run']/('step-'+str(spec['step']))
 a.main_dir=root/f'{a.variant}_{a.benchmark}_main'/spec['run']/'step-4264'
 a.plan_json=a.plan_json or a.output_root/'_plans'/(a.benchmark+'.json')
 return a

def forwarded(a):
 out=['--task',a.task]
 for k in ('checkpoint','initial_checkpoint','dataset_dir','metadata_json','audio_root','parquet','evaluation_script','plan_json','output_root','text_model_dir','whisper_dir','smoke_rows','expected_binding','legacy_results_dir','legacy_4e_root','frontend_cache_root'):
  x=getattr(a,k,None)
  if x is not None:out+=['--'+k.replace('_','-'),str(x)]
 return out

def source_identity():
 manifest=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'));values={}
 root=common.ROOT.parent.parent
 for rel,expected in manifest['files'].items():
  actual=hashlib.sha256((root/rel).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
  if actual!=expected:raise ValueError('protected inherited source changed: '+rel)
  values[rel]=actual
 for path in sorted(PACKAGE.iterdir()):
  if path.suffix in ('.py','.sh','.json')and path.name!='LOCAL_VALIDATION.json':values[NAME+'/'+path.name]=hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
 path=PACKAGE.parent/('run_'+NAME+'_3090.sh');values[path.name]=hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
 return common.sha(values)
