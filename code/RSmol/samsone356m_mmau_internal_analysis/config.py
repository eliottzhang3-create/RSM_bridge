"""MMAU1000: exact T1 continuation vs R2M5, three whole-audio conditions and all cyclic orders."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_internal_common import configuration as shared

PACKAGE = Path(__file__).resolve().parent
NAME = PACKAGE.name
NAMESPACE = NAME+'_step4264_fp32_v1'
BENCHMARK = 'mmau'
MODELS = {
    't1': shared.registration('samsone356m_resume_bodylast_eval', 't1_resume3000_original'),
    'mesh': shared.registration('samsone356m_mesh_permute_acoustic_eval', 'mesh_l2_permute')}
MODELS['t1']['runtime'] = 'samsone356m_mmau_internal_analysis.runtime_t1'
AUDIOS = ('correct', 'silence', 'donor')
TASKS = {m+'_'+audio: (m, audio) for m in MODELS for audio in AUDIOS}
STRENGTH = ((.25, 'lambda_025'), (.5, 'lambda_050'), (.75, 'lambda_075'))
DROP = shared.REGIONS
EDGES = {'KO_OA2': ('options', 'audio'), 'KO_AO2': ('answer', 'options'), 'KO_AA2': ('answer', 'audio')}
sha, file_sha = common.sha, common.file_sha


def protocol():
    return dict(version=1, benchmark='MMAU_test_mini_official1000', models=MODELS, tasks=TASKS,
        dtype='float32', batch_size=1, seed=1234, amp=False, tf32=False, use_cache=False,
        views='all K cyclic orders, candidate-content aligned; not all factorial permutations',
        audio='whole native audio input: correct / zero processed waveform with same valid mask / source-duration matched same-task donor',
        encoded_input='unchanged official reader file preference and embedded fallback; original encoded bytes staged verbatim under output/_input_audio; no transcode',
        t1_provenance='strict final4264 and recorded491-step3000 lineage required; external source file additionally verified if present; absence explicitly recorded, no source state restored',
        exits='T1 native32 only; MeSH Early=Read(M1,Rf(X2)), Full=Read(M2,Rf(X2)); actual Coda29..32 and one FinalNorm',
        mechanism_scope='mesh_correct original order only; three strength points, seven disjoint regional drops, three Core2 attention knockouts',
        strength=[0, .25, .5, .75, 1], drop=list(DROP), edges=EDGES,
        answer='native answer cue and final prediction position; no ground-truth tokens supplied',
        source='new MMAU source/byte groups and donor dependency components; never reuse MMAR folds/counts',
        transfer='compact decisions/router moments/source geometry; normal original-order router probabilities only; no full hidden/prefix/audio/weights',
        numerical='finite/structure strict; native logit and endpoint disagreement recorded without tolerance abort')


def names(variant, audio, shift):
    if variant == 't1':
        return {'Baseline': dict(kind='baseline', logical=32)}
    result = {'Early': dict(kind='early', logical=32), 'Full': dict(kind='full', logical=47)}
    if audio == 'correct' and shift == 0:
        result.update({name: dict(kind='strength', logical=47) for _, name in STRENGTH})
        result.update({'drop_'+r: dict(kind='region', logical=47) for r in DROP})
        result.update({name: dict(kind='attention', logical=47) for name in EDGES})
    return result


def inventory(task, row):
    variant, audio = TASKS[task]
    n = len(row['choices'])
    return {f'r{shift:02d}/'+name: dict(meta, order=list(range(shift, n))+list(range(shift)))
            for shift in range(n) for name, meta in names(variant, audio, shift).items()}


def parser(submission=False): return shared.parser(__import__(__name__, fromlist=['']), submission)
def resolve(a): return shared.resolve(__import__(__name__, fromlist=['']), a)
def forwarded(a): return shared.forwarded(a)
def source_identity(): return shared.source_identity(__import__(__name__, fromlist=['']))
