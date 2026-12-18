from pathlib import Path
from mizar_ced_loop_exit_analysis import config as parent

ROOT, REMOTE = parent.ROOT, parent.REMOTE
PACKAGE = Path(__file__).resolve().parent
SCHEMA = 'mizar_ced_native_slots_clean_silence_v1'
OUTPUT = REMOTE/'outputs/RSmol/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1'
TARGETS = ('mesh', 'recursive')
CONDITIONS = ('clean', 'silence')
PHASES = ('prefix', 'loop1', 'loop2')
MEMORY_PHASES = ('initial', *PHASES)
SOURCES = ('embedding', 'prefix', 'loop1', 'loop2')
REGIONS = ('audio', 'sep', 'question', 'options', 'eos', 'padding', 'boundary', 'special', 'decision')
SEED = 1234
TRACE_PER_BENCHMARK = 50
PROTOCOL = {
    'schema': SCHEMA, 'parent_input_protocol': parent.PROTOCOL,
    'targets': list(TARGETS), 'conditions': list(CONDITIONS), 'questions': 2000,
    'silence': 'zeros640000_FP32_waveform_through_own_native_CED_mapper',
    'observation': 'read_only_module_hooks_on_native_full_forward_no_state_interventions',
    'routes': 'native_prefix_loop1_loop2_write_read_unchanged',
    'regions': list(REGIONS), 'decision': 'position382_overlay_not_generated_answer',
    'boundary_tokens': 'nonwhitespace_character_overlap_multiple_regions_or_choices',
    'source_decomposition': 'slot_b=indicator_b0_E+wpre_b_P+w1_b_C1+w2_b_C2',
    'slot0': 'initial_embedding_plus_all_learned_additive_writes_not_immutable_anchor',
    'lens': 'original_final_norm_and_head_on_decision_slots_and_native_reads_no_coda',
    'lens_stages': list(PHASES), 'lens_head': 'full49152_vocabulary_FP32_no_fitted_probe',
    'readouts': {t: parent.TARGETS[t]['readouts'] for t in TARGETS},
    'routes_npz': 'phase3_write_read2_position383_slot5_FP32',
    'raw_source_trace': {'per_benchmark': TRACE_PER_BENCHMARK, 'seed': SEED,
        'selection': 'first50_sha256_seed_key_per_benchmark_independent_of_gold_or_correctness'},
    'zero_norm_cosine': 'NaN_in_npz_null_in_JSON_excluded_with_explicit_n',
    'region_aggregation': 'mean_within_question_then_equal_question_mean',
    'bootstrap': parent.PROTOCOL['bootstrap'],
    'scope': 'native_observation_and_input_silence_no_slot_ablation_mean_route_or_attention_knockout',
}
