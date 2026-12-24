"""Legacy first two views, then maximize unused correct-option positions."""
from copy import deepcopy
import hashlib
from itertools import permutations
import re
from mizar_s3_data_prepare.io_utils import canonical,digest
from samsone_s2_data_prepare.schema import validate_s2

LEGACY_VERSION='s2_epoch2_uniform24_v1'
LEGACY_FOUR_POLICY=dict(version='four_epochs_legacy2_unused_gold_v1',seed=1234,epoch1='original',epoch2=LEGACY_VERSION,
    epoch3='choose uniform permutation with gold position unused in epochs1-2',
    epoch4='choose uniform permutation with gold position unused in epochs1-3',
    key='original dataset seal/sample_key/epoch/seed; independent of rank/worker/global RNG',
    gold='inverse original slot identity; preserve full original answer body',
    maximum_distinct='4 if first two gold positions differ, otherwise3')
POLICY=dict(version='joint_four_epochs_exact_495_502_views_v1',text_epochs=[1,2,3,4],legacy=LEGACY_FOUR_POLICY,
    sample_order='randperm(seed+0),randperm(seed+1),randperm(seed+2),randperm(seed+3)',historical_views='all four trained once')
PERMUTATIONS=tuple(permutations(range(4)))

def pick(key,count):
    limit=(1<<256)//count*count;counter=0
    while True:
        value=int.from_bytes(hashlib.sha256(key+b'\0'+str(counter).encode('ascii')).digest(),'big')
        if value<limit:return value%count
        counter+=1

def permutation(sample_key,dataset_seal):
    key=canonical(dict(domain=LEGACY_VERSION,seed=1234,dataset_seal=dataset_seal,sample_key=sample_key,epoch=2)).encode('utf-8')
    return PERMUTATIONS[pick(key,24)]

def orders(row,seal):
    result=[(0,1,2,3),permutation(row['sample_key'],seal)];gold=row['gold_option_index']
    for epoch in (3,4):
        used={order.index(gold) for order in result}
        candidates=[p for p in PERMUTATIONS if p.index(gold) not in used]
        key=canonical(dict(domain=LEGACY_FOUR_POLICY['version'],seed=1234,dataset_seal=seal,sample_key=row['sample_key'],epoch=epoch)).encode('utf-8')
        result.append(candidates[pick(key,len(candidates))])
    return result

def derive(row,order):
    validate_s2(row)
    result=deepcopy(row);gold=order.index(row['gold_option_index'])
    result['choices']=[row['choices'][i] for i in order]
    result.update(gold_option_index=gold,gold_letter='abcd'[gold])
    result['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',result['choices']))
    match=re.match(r'^(\s*)([a-d])(\))',row['answer'])
    if not match or match[2]!=row['gold_letter']:raise ValueError('unrecognized answer label')
    result['answer']=row['answer'][:match.start(2)]+'abcd'[gold]+row['answer'][match.end(2):]
    validate_s2(result)
    if order==(0,1,2,3):result=deepcopy(row)
    return result,dict(sample_key=row['sample_key'],new_to_old=list(order),original_gold=row['gold_option_index'],new_gold=gold,
        original_metadata_sha256=digest(row),derived_metadata_sha256=digest(result),input_sha256=digest(result['input']),answer_sha256=digest(result['answer']))

def permute_record(row,dataset_seal):return derive(row,permutation(row['sample_key'],dataset_seal))

def all_views(row,seal):return [derive(row,order) for order in orders(row,seal)]

def select_view(item,epoch):
    if type(epoch) is not int or epoch not in range(4):raise ValueError('epoch must be0..3')
    return item if epoch==0 else {**item,**item['epoch_views'][epoch-1]}
