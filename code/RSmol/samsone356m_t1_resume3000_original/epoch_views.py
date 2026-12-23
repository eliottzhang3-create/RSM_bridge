"""Original option order for the continuation; no permutation is computed."""
from copy import deepcopy
from mizar_s3_data_prepare.io_utils import digest
from samsone_s2_data_prepare.schema import validate_s2

POLICY=dict(version='t1_step3000_original_continuation_v1',source_step=3000,
    inherited_history='original T1: epoch1 original, epoch2 prefix uniform24',
    continuation='original manifest question/choices/answer; no option permutation',
    sample_order='retain source randperm(seed+epoch) and exact update cursor',
    supervision='original complete answer label/body/EOS')


def original_record(row,dataset_seal):
    validate_s2(row)
    return deepcopy(row),dict(sample_key=row['sample_key'],new_to_old=[0,1,2,3],
        original_gold=row['gold_option_index'],new_gold=row['gold_option_index'],
        original_metadata_sha256=digest(row),derived_metadata_sha256=digest(row),
        input_sha256=digest(row['input']),answer_sha256=digest(row['answer']))


def select_view(item,epoch):
    if type(epoch) is not int or epoch not in (0,1):raise ValueError('zero-based epoch must be0 or1')
    return item if epoch==0 else {**item,**item['epoch2']}
