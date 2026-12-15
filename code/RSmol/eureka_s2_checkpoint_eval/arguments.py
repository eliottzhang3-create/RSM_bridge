"""Dependency-light six-job CLI and source/forward protocol identities."""
import argparse
import hashlib
from pathlib import Path
from eureka_audio import common
from . import registry

BINDINGS=('checkpoint','catalog','prompt','assets','source','environment')


def protocol():
    return dict(version=1,model='Eureka-Audio-Instruct_S2_step8526',dtype='bfloat16_mixed',
        original_parameters='bfloat16',added_parameters='float32',attention='sdpa',
        seed=1234,tf32=False,batch_size=1,enable_thinking=False,
        prompt='original_question_fixed_original_slot_lowercase_labels_no_extra_instruction',
        template='native_audio_first_nonthinking_generation_prefix_same_as_S2',
        audio='SoundFile_float32_native_mono16k_pad1280_numpy_mel128_chunk3000_full_recording',
        generation='full_prefix_recompute_actual_training_decoder_final_exit_only',
        audio_encoder_calls_per_question=1,use_cache=False,max_new_tokens=512,
        do_sample=False,num_beams=1,repetition_penalty=1.05,eos_token_id=151645,pad_token_id=151643,
        decode='filter_ids_lt_151676_skip_special_tokens_no_strip',
        scoring='leading_first_option_letter_and_unchanged_official_raw_text_or_ADQA_v3',
        no_GT_in_generation=True,truncation=False)


def parser(submission=False):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=(*registry.MODELS,'all') if submission else tuple(registry.MODELS))
    p.add_argument('benchmark',choices=(*registry.ROWS,'all') if submission else tuple(registry.ROWS))
    p.add_argument('--model-dir',type=Path,default=common.REMOTE/'models/Eureka')
    for n in ('dataset-dir','metadata-json','parquet','audio-root','evaluation-script','output-root','output-dir'):
        p.add_argument('--'+n,type=Path)
    p.add_argument('--check-args',action='store_true')
    p.add_argument('--score-only',action='store_true')
    if submission:p.add_argument('--preflight-only',action='store_true')
    for n in BINDINGS:p.add_argument('--expected-'+n+'-sha256')
    return p


def resolve(a):
    a.checkpoint=registry.checkpoint(a.model)
    a.output_dir=a.output_dir or registry.output(a.model,a.benchmark,a.output_root)
    task=a.benchmark
    a.dataset_dir=a.dataset_dir or common.REMOTE/('data/MMAU_test_mini' if task=='mmau' else 'data/MMAR' if task=='mmar' else 'data/ADQA')
    a.metadata_json=a.metadata_json or a.dataset_dir/('mmau-test-mini.json' if task=='mmau' else 'MMAR-meta.json' if task=='mmar' else 'eval.jsonl')
    if task=='adqa':
        if any(getattr(a,k) is not None for k in ('parquet','audio_root','evaluation_script')):
            raise ValueError('ADQA uses dataset-relative audio and the existing v3 local scorer')
    else:
        a.audio_root=a.audio_root or a.dataset_dir/('test-mini-audios' if task=='mmau' else 'mmar-audio')
        a.evaluation_script=a.evaluation_script or a.dataset_dir/('evaluation.py' if task=='mmau' else 'code/evaluation.py')
        if task=='mmau':a.parquet=a.parquet or a.dataset_dir/'test_mini.parquet'
        elif a.parquet is not None:raise ValueError('MMAR has no parquet override')
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,v.expanduser().absolute())
    protected=[a.model_dir,a.dataset_dir,a.checkpoint.parent]
    if a.audio_root:protected.append(a.audio_root)
    out=a.output_dir.resolve()
    if any(out==p.resolve() or out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out) for p in protected):
        raise ValueError('output must be separate from model, checkpoint and data')
    return a


def source_paths():
    paths=[*registry.PACKAGE.glob('*.py'),registry.PACKAGE/'run.sh',registry.PACKAGE/'parent_sources.json',
        common.ROOT/'run_eureka_s2_checkpoint_eval_3090.sh']
    for name in ('eureka_audio',*(s['package'] for s in registry.MODELS.values()),'samsone_eval',
                 'samsone_stage1','samsone356m_adqa_eval','samsone_s2_data_prepare','mizar_s3_data_prepare'):
        paths+=list((common.ROOT/name).rglob('*.py'))
    paths+=list((common.ROOT/'eureka_audio/upstream').glob('*.json'))
    paths += [common.ROOT/'scripts'/n for n in ('evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py',
        'evaluate_mmar_5_10x2_5_mesh_mellow.py','rescore_eureka_first_option.py','audit_mizar_s1_raw_audio.py')]
    return sorted(set(paths))


def source_identity():
    return common.sha({p.relative_to(common.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_paths()})


def forwarded(a):
    result=[a.model,a.benchmark]
    for k in ('model_dir','dataset_dir','metadata_json','parquet','audio_root','evaluation_script','output_dir',
              *('expected_'+n+'_sha256' for n in BINDINGS)):
        if getattr(a,k) is not None:result+=['--'+k.replace('_','-'),str(getattr(a,k))]
    return result
