"""Frozen identities; one native prompt, 24 decisions across two models."""
import argparse
import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REMOTE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
NAMESPACE = 'samsone356m_mesh_mmar_analysis_step4264_fp32_v1'
MESH_DIRECTORY = 'mesh_v2'
ROWS = 1000
MODELS = {
    'mesh': dict(route='samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1',
                 run='formal_20261218_235533710792184', schema=454, stage='MESH_STAGE2'),
    'baseline': dict(route='samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1',
                     run='formal_20261219_185111308657375', schema=455, stage='NONLOOP_STAGE2'),
}
ROUTERS = ('write_pre', 'read_pre', 'write_0', 'read_0', 'write_1', 'read_final')
REGIONS = ('audio', 'question', 'option_label', 'option_body', 'answer_cue',
           'readout', 'sep', 'separator', 'mixed')
SOURCES = ('embedding', 'prelude', 'loop0', 'loop1')
LAMBDAS = (0., .25, .5, .75, 1.)
STATIC = ('static_write', 'static_read', 'static_both')
BINDINGS = ('catalog', 'prompts', 'checkpoint', 'source', 'assets')


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def conditions(model, final=True):
    if model == 'baseline':
        return ('baseline',)
    result = ('full', 'early', 'lambda_025', 'lambda_050', 'lambda_075')
    result += tuple(f'read_block_t{t}_s{s}' for t in range(3) for s in range(5))
    return result+STATIC if final else result


def protocol():
    return dict(version=1, dataset='MMAR', rows=ROWS, models=MODELS,
        dtype='float32', batch_size=1, seed=1234, use_cache=False, autocast=False, tf32=False,
        frontend='native_SoundFile_FP32_per_channel16k_mono_first30s_rightpad480000_Whisper50_twoSEP',
        prompt='original_order_native_lowercase_ASCII_exact_space_answer_colon_space',
        letter='bare_lowercase_single_retained_token_a_through_original_last_slot',
        readout='last_prefix_position_predicting_first_answer_token_no_answer_input',
        empty_slots='retain_original_candidates; additionally_export_masked_sensitivity',
        gold='unique_strip_lower_exact_text_only; unavailable_counts_wrong_in_all1000_accuracy',
        decoding='no_free_generation_no_official_score', context=8192,
        early='read_final(M1,query=normal_H1); skip_Core1_and_write1; full_sequence_coda',
        strength='read_final(M1+lambda*(M2-M1),normal_H1); lambda_0_025_050_075_1',
        read_block='one_stage_one_slot; stable_softmax_other_four_logits; subsequent_computation_recomputed',
        static='other_audio_group_folds_question_equal_stage_region_mean; readout_separate',
        folds=5, fold_assignment='sorted_sha256_audio_relative_groups_round_robin',
        analysis='local_workspace_only', conditions={m:conditions(m) for m in MODELS})


def root():
    from samsone_stage1 import common
    return common.ROOT


def parents(verify=True):
    files = json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
    if verify:
        changed = [name for name, expected in files.items() if not (root().parent.parent/name).is_file()
            or hashlib.sha256((root().parent.parent/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected]
        if changed:
            raise ValueError('protected dependency sources changed: '+repr(changed))
    return files


def source_manifest():
    sources = {p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for p in sorted(PACKAGE.iterdir()) if p.suffix in ('.py', '.json', '.sh')}
    launcher = root()/'run_samsone356m_mesh_mmar_analysis_3090.sh'
    # A staged development checkout has its launcher next to PACKAGE too.
    if not launcher.exists():
        launcher = PACKAGE.parent/launcher.name
    sources['launcher'] = hashlib.sha256(launcher.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    actual = {n:hashlib.sha256((root().parent.parent/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for n in parents(False)}
    return dict(collector=sources, dependencies=actual)


def source_identity():
    return sha(source_manifest())


def parser(submission=False, fixed_model=None):
    from samsone_stage1 import common
    p = common.parser(__doc__)
    p.set_defaults(checkpoint=None, text_model_dir=str(root()/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('all', *MODELS))
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--model', choices=(fixed_model,) if fixed_model else tuple(MODELS),
                       default=fixed_model, required=fixed_model is None)
    p.add_argument('--initial-checkpoint', type=Path, default=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
    p.add_argument('--dataset-dir', type=Path, default=REMOTE/'data/MMAR')
    p.add_argument('--metadata-json', type=Path)
    p.add_argument('--audio-root', type=Path)
    p.add_argument('--output-root', type=Path, default=REMOTE/'outputs/RSmol'/NAMESPACE)
    p.add_argument('--check-args', action='store_true')
    for key in BINDINGS:
        p.add_argument('--expected-'+key+'-sha256')
    return p


def resolve(a):
    spec = MODELS[a.model]
    a.checkpoint = a.checkpoint or REMOTE/'outputs/RSmol'/spec['route']/spec['run']/'formal/checkpoints/model--step-4264.ckpt'
    a.metadata_json = a.metadata_json or a.dataset_dir/'MMAR-meta.json'
    a.audio_root = a.audio_root or a.dataset_dir/'mmar-audio'
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().absolute())
    a.output_dir = a.output_root/(MESH_DIRECTORY if a.model == 'mesh' else 'baseline')
    a.dtype, a.benchmark = 'float32', 'mmar'
    for path in (a.dataset_dir, a.audio_root, a.checkpoint.parent, a.initial_checkpoint.parent, root()):
        if (a.output_root == path or a.output_root.is_relative_to(path) or path.is_relative_to(a.output_root)):
            raise ValueError('output root must be isolated from code, model and data roots')
    return a


def forwarded(a):
    result = ['--model', a.model]
    for key in ('checkpoint', 'initial_checkpoint', 'text_model_dir', 'whisper_dir', 'dataset_dir',
                'metadata_json', 'audio_root', 'output_root', *('expected_'+k+'_sha256' for k in BINDINGS)):
        value = getattr(a, key)
        if value is not None:
            result += ['--'+key.replace('_', '-'), str(value)]
    return result
