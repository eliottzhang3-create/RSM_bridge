"""Exact checkpoint registrations and dependency-light experiment protocol."""
import argparse
import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REMOTE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
NAME = 'samsone356m_mesh_second_loop'
NAMESPACE = NAME+'_mmar_step4264_fp32_v1'
ROWS = 1000
MODELS = {
    's1s2': dict(route='samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1',
        run='formal_20261218_235533710792184', schema=454, stage='MESH_STAGE2',
        runtime='samsone356m_stage2_compare_eval.runtime'),
    's2only': dict(route='samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261220_183725605510456', schema=457, stage='MESH_STAGE2_FROM_RELEASED',
        runtime='samsone356m_mesh_stage2_from_released_eval.runtime'),
}
REGIONS = ('audio','question','options','answer','sep')
KNOCKOUTS = {'options_audio':('options','audio'), 'answer_audio':('answer','audio'),
             'answer_options':('answer','options')}
CLEAN = ('full','early', *('drop_'+r for r in REGIONS), *('attn_'+r for r in KNOCKOUTS))
BINDINGS = ('catalog','prompts','rotations','checkpoint','source','assets','reuse')

def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def root():
    from samsone_stage1 import common
    return common.ROOT

def protocol():
    return dict(version=1,dataset='MMAR1000',models=MODELS,dtype='float32',batch_size=1,
        seed=1234,use_cache=False,amp=False,tf32=False,frontend_device='cpu',lm_device='single_cuda',
        clean=list(CLEAN),silence=['full','early'],permutation='all_K_cyclic_rotations_including_original',
        early='read_final(first_loop_memory,query=normal_second_loop_entry); full_sequence_coda',
        regions=list(REGIONS),answer='answer_cue_including_readout; no_gold_token_input',
        sep='two_special_SEP_plus_standalone_text_separators; no_mixed_tokens',
        region_drop='H_E+(1-region_mask)*(H_F-H_E); full_sequence_coda',
        attention=dict(query_reads_key=KNOCKOUTS,scope='second_Core_only_all15layers_all_heads',
            operation='add_negative_infinity_to_selected_causal_allowed_logits_before_softmax',
            routers='normal_second_loop_entry_query_unchanged'),
        silence_policy='zero_processed_waveform_preserve_original_crop_pad_mask; real_Whisper_and_projector',
        audio='native_SoundFile_FP32_per_channel16k_mono_first30s_rightpad480000',
        choices='original_empty_and_duplicate_slots_preserved; bare_lowercase_single_token_letters',
        gold='unique_exact_strip_lower_mapping; unavailable_wrong_in_strict1000_accuracy',
        score='first_answer_letter_diagnostic_not_official_generation',analysis='local_workspace_only')

def parents(verify=True):
    values=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
    if verify:
        changed=[n for n,h in values.items() if not (root().parent.parent/n).is_file() or
            hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
        if changed: raise ValueError('protected dependencies changed: '+repr(changed))
    return values

def source_identity():
    values={p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        for p in sorted(PACKAGE.iterdir()) if p.suffix in ('.py','.sh','.json')}
    launcher=PACKAGE.parent/('run_'+NAME+'_3090.sh')
    values['launcher']=hashlib.sha256(launcher.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    values['actual_dependencies']={n:hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in parents(False)}
    return sha(values)

def parser(submission=False):
    from samsone_stage1 import common
    p=common.parser(__doc__)
    p.set_defaults(checkpoint=None,text_model_dir=str(root()/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target',choices=('all',*MODELS))
        p.add_argument('--preflight-only',action='store_true')
    else: p.add_argument('--variant',choices=MODELS,required=True)
    p.add_argument('--initial-checkpoint',type=Path,default=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
    p.add_argument('--dataset-dir',type=Path,default=REMOTE/'data/MMAR')
    p.add_argument('--metadata-json',type=Path)
    p.add_argument('--audio-root',type=Path)
    p.add_argument('--output-root',type=Path,default=REMOTE/'outputs/RSmol'/NAMESPACE)
    p.add_argument('--prior-root',type=Path,default=REMOTE/'outputs/RSmol/samsone356m_mesh_mmar_analysis_step4264_fp32_v1/mesh_v2')
    p.add_argument('--no-prefix-reuse',action='store_true')
    p.add_argument('--check-args',action='store_true')
    for k in BINDINGS: p.add_argument('--expected-'+k+'-sha256')
    return p

def resolve(a):
    s=MODELS[a.variant]
    a.checkpoint=a.checkpoint or REMOTE/'outputs/RSmol'/s['route']/s['run']/'formal/checkpoints/model--step-4264.ckpt'
    a.metadata_json=a.metadata_json or a.dataset_dir/'MMAR-meta.json'
    a.audio_root=a.audio_root or a.dataset_dir/'mmar-audio'
    for k,v in vars(a).items():
        if isinstance(v,Path): setattr(a,k,v.expanduser().absolute())
    a.model,a.benchmark,a.dtype='mesh','mmar','float32'
    a.output_dir=a.output_root/a.variant/s['run']/'step-4264'
    protected=(a.dataset_dir,a.audio_root,a.checkpoint.parent,a.initial_checkpoint.parent,root(),a.prior_root)
    if any(a.output_root==p or a.output_root.is_relative_to(p) or p.is_relative_to(a.output_root) for p in protected):
        raise ValueError('output must be isolated from source, prior results, datasets and checkpoints')
    return a

def forwarded(a):
    result=['--variant',a.variant]
    for k in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','dataset_dir','metadata_json',
              'audio_root','output_root','prior_root',*('expected_'+n+'_sha256' for n in BINDINGS)):
        v=getattr(a,k,None)
        if v is not None: result+=['--'+k.replace('_','-'),str(v)]
    if a.no_prefix_reuse: result.append('--no-prefix-reuse')
    return result
