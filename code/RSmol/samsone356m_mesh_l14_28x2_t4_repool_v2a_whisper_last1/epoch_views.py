"""Deterministic epoch-two option permutations; copied into each isolated route."""
from copy import deepcopy
import hashlib
from itertools import permutations
import re
from mizar_s3_data_prepare.io_utils import canonical, digest
from samsone_s2_data_prepare.schema import validate_s2

POLICY = dict(version='s2_epoch2_uniform24_v1', permutation_seed=1234,
    epoch1='original', epoch2='uniform_all24_including_identity',
    key='dataset_seal+sample_key+epoch2+permutation_seed',
    gold='inverse original slot index; preserve original answer body',
    rng='SHA256 rejection sampling; no global/rank/worker RNG')
PERMUTATIONS = tuple(permutations(range(4)))


def permutation(sample_key, dataset_seal):
    key=canonical(dict(domain=POLICY['version'],seed=POLICY['permutation_seed'],
        dataset_seal=dataset_seal,sample_key=sample_key,epoch=2)).encode('utf-8')
    limit=(1<<256)//24*24
    counter=0
    while True:
        value=int.from_bytes(hashlib.sha256(key+b'\0'+str(counter).encode('ascii')).digest(),'big')
        if value<limit:return PERMUTATIONS[value%24]
        counter+=1


def permute_record(row, dataset_seal):
    validate_s2(row)
    order=permutation(row['sample_key'],dataset_seal)
    result=deepcopy(row)
    result['choices']=[row['choices'][i] for i in order]
    gold=order.index(row['gold_option_index'])
    result['gold_option_index']=gold;result['gold_letter']='abcd'[gold]
    result['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',result['choices']))
    # Parent validation accepts whitespace normalization. Preserve every byte
    # of the original answer body and leading whitespace while changing label.
    match=re.match(r'^(\s*)([a-d])(\))',row['answer'])
    if not match or match[2]!=row['gold_letter']:raise ValueError('unrecognized original answer label')
    result['answer']=row['answer'][:match.start(2)]+'abcd'[gold]+row['answer'][match.end(2):]
    validate_s2(result)
    if order==(0,1,2,3):result=deepcopy(row)
    audit=dict(sample_key=row['sample_key'],new_to_old=list(order),
        original_gold=row['gold_option_index'],new_gold=gold,
        original_metadata_sha256=digest(row),derived_metadata_sha256=digest(result),
        input_sha256=digest(result['input']),answer_sha256=digest(result['answer']))
    return result,audit


def select_view(item, epoch):
    if type(epoch) is not int or epoch not in (0,1):raise ValueError('zero-based epoch must be 0 or 1')
    if epoch==0:return item
    view=item['epoch_views'][0]
    return {**item,**view}


def all_views(row,seal):
    from mizar_s3_data_prepare.io_utils import digest
    identity=dict(sample_key=row['sample_key'],new_to_old=[0,1,2,3],original_gold=row['gold_option_index'],new_gold=row['gold_option_index'],original_metadata_sha256=digest(row),derived_metadata_sha256=digest(row),input_sha256=digest(row['input']),answer_sha256=digest(row['answer']))
    return [(row,identity),permute_record(row,seal)]
