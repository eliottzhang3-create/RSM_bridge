"""Exact checkpoint bindings and the approved six-readout experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
REMOTE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
SCHEMA = 'mizar_ced_loop_exit_mmau_mmar_v1'
OUTPUT = REMOTE / 'outputs/RSmol/mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1'
IMAGE = 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1'
SEED = 1234
GROUPS = {
    'mmau': {'perception': 331, 'semantic': 230, 'reasoning': 439},
    'mmar': {'Signal Layer': 43, 'Perception Layer': 404,
             'Semantic Layer': 412, 'Cultural Layer': 141},
}
SCHEDULE = tuple(range(15)) + tuple(range(5, 15)) + tuple(range(15, 20))
TARGETS = {
    'base': {
        'family': 'base', 'variant': 'base',
        'run': 'mizar_s1_ced_small_gbs256_5090/formal_20261026_193830617147305',
        'route': 'mizar_stage1_fixed20_gbs256_3epochs_ced_small',
        'adapter': 'mizar_s1_ced_eval_runtime', 'readouts': ['base_full'],
    },
    'recursive': {
        'family': 'recursive', 'variant': 'recursive_5_10_5',
        'run': 'mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_20261028_160823559722647',
        'route': 'mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small',
        'adapter': 'mizar_s1_ced_recursive_eval_runtime',
        'readouts': ['recursive_t1', 'recursive_t2'],
    },
    'mesh': {
        'family': 'mesh', 'variant': 'recursive_mesh',
        'run': 'mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256',
        'route': 'mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small',
        'adapter': 'mizar_s1_ced_recursive_mesh_eval_runtime',
        'readouts': ['mesh_t1_direct', 'mesh_t1_bridge', 'mesh_t2'],
    },
}
PAIRS = {
    'base': [],
    'recursive': [('recursive_t1', 'recursive_t2')],
    'mesh': [('mesh_t1_direct', 'mesh_t1_bridge'),
             ('mesh_t1_bridge', 'mesh_t2'), ('mesh_t1_direct', 'mesh_t2')],
}
PROTOCOL = {
    'schema': SCHEMA, 'rows': {'mmau': 1000, 'mmar': 1000},
    'selection': 'all_rows_no_correctness_or_audio_dependence_screening',
    'audio': 'native_CED_fixed20_mono32k_center_crop_or_right_pad_then_split10',
    'prefix': [126, 1, 256], 'readout_position_0based': 382,
    'prompt': 'original_CED_fixed_order_lowercase_native_tokenize_EOT_visible_bang_pad256',
    'attention_mask': None, 'use_cache': False, 'dtype': 'float32',
    'autocast': False, 'tf32': False, 'temperature': 1.0,
    'classification': 'bare_lowercase_single_letter_no_candidate_tokens_appended',
    'empty_slots': 'retain_original_indices_null_scores_exclude_from_argmax',
    'ties': 'first_valid_original_slot',
    'unmapped_gold': 'count_wrong_full_accuracy_denominator_NLL_null',
    'gold_mmau': 'unique_exact_original_else_first_case_insensitive_stripped_match',
    'gold_mmar': 'unique_case_insensitive_stripped_match_else_unmapped',
    'mesh_direct': 'final_read_router_2(memory_after_write1,query=loop1_input_H0)',
    'mesh_bridge': 'final_read_router_2(memory_after_write1,query=normal_read1_H1)',
    'mesh_t2': 'native_two_loops_final_read_router_2(memory_after_write2,query=H1)',
    'memory': 'fresh_embedding_slot0_plus_native_prefix_and_completed_loop_writes',
    'coda': 'full_sequence_physical15_to19_then_one_final_norm_and_original_head',
    'score': 'diagnostic_letter_accuracy_not_official_free_generation',
    'native_equivalence': {'first_rows_per_benchmark': 3, 'also_last_row': True,
                           'atol': 2e-5, 'rtol': 2e-5},
    'bootstrap': {'replicates': 2000, 'seed': SEED, 'unit': 'paired_question',
                  'interval': 'percentile_95'},
}


def binding(name, route_base=None):
    spec = dict(TARGETS[name])
    run = REMOTE / 'outputs/RSmol' / spec['run']
    spec.update(target=name, checkpoint=run / 'formal/checkpoints/model--step-17313.ckpt',
                runtime_config=run / 'formal/runtime.json',
                route_root=(Path(route_base) if route_base else PACKAGE /
                            'training_snapshot/code/RSmol/mellow_official_training_c8204d8_adamw_cosine') / spec['route'])
    return spec
