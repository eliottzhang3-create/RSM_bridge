"""CA branch necessity/content/retrieval experiments; native50 always correct."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_internal_common import configuration as shared

PACKAGE = Path(__file__).resolve().parent
NAME = PACKAGE.name
NAMESPACE = NAME+'_step4264_fp32_v1'
BENCHMARK = 'mmar'
MODELS = {
    'bodylast': shared.registration('samsone356m_resume_bodylast_eval', 'acoustic_bodylast_qnorm'),
    'alltokens': shared.registration('samsone356m_mesh_permute_acoustic_eval', 'acoustic_qnorm')}
TASKS = {m: (m, 'correct') for m in MODELS}
CONDITIONS = ('Normal', 'Early', 'CA-Off', 'CA-Donor', 'CA-Coarse', 'CA-Uniform', 'CA-Shared', 'CA-Label-Off', 'CA-Body-Off')
CASE_ROWS = (0, 100, 200, 400, 700, 999)
sha, file_sha = common.sha, common.file_sha


def protocol():
    return dict(version=1, benchmark='MMAR1000', models=MODELS, tasks=TASKS, conditions=list(CONDITIONS),
        dtype='float32', batch_size=1, seed=1234, amp=False, tf32=False, use_cache=False,
        native_audio='correct50 for every condition; same first Core and X2 within a checkpoint/question',
        query='trained exact496 all-option tokens / current498 body-last only; original Core1 direct output',
        router_query='original uninjected X2; write1/read_final weights shared across CA conditions',
        early='Read(M1, read_final(X2)) -> actual Coda29..32 -> one FinalNorm/head',
        coarse='Pool150 features: local consecutive3 weighted by valid raw-frame counts, repeated to original positions/mask',
        donor='only CA features and mask; canonical historical MMAR source/duration plan unchanged',
        uniform='each head uniform over valid CA positions; retain V/O and query injection mask',
        shared='per-candidate mean then equal-candidate mean of O outputs; broadcast at original query positions; nonlocal diagnostic',
        label_body_off='zero only selected residual positions; prompt and queries unchanged; pure whitespace query positions retained',
        aliases={'bodylast': {'CA-Label-Off': 'Normal', 'CA-Body-Off': 'CA-Off'}},
        case_rows=list(CASE_ROWS), transfer='compact decisions/geometry/router probabilities and predefined CA heatmaps; no hidden/prefix/audio/weights',
        numerical='shape/finite/inventory strict; model floating discrepancies recorded without an atol/rtol abort')


def inventory(task, row):
    return {'r00/'+name: dict(order=list(range(len(row['choices']))), kind='early' if name == 'Early' else 'ca',
                            logical=32 if name == 'Early' else 47) for name in CONDITIONS}


def parser(submission=False): return shared.parser(__import__(__name__, fromlist=['']), submission)
def resolve(a): return shared.resolve(__import__(__name__, fromlist=['']), a)
def forwarded(a): return shared.forwarded(a)
def source_identity(): return shared.source_identity(__import__(__name__, fromlist=['']))
