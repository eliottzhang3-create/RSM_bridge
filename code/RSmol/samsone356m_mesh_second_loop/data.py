"""Native BPE ownership and content-preserving cyclic permutations."""
import copy
from samsone356m_mesh_mmar_analysis import data as original
from . import config

catalog=original.catalog

def groups(description):
    mapping=dict(audio='audio',question='question',option_label='options',option_body='options',
        answer_cue='answer',readout='answer',sep='sep',separator='sep')
    base=description['base_regions']
    if any(r not in mapping for r in base):
        raise ValueError('ambiguous BPE boundary cannot silently enter a region: '+repr(set(base)-set(mapping)))
    value=[mapping[r] for r in base]
    # Native BPE ends in a standalone space. The old static profile explicitly
    # calls this position readout even though base_regions labels it separator.
    if description['regions'][-1]!='readout': raise ValueError('last prefix position must be readout')
    value[-1]='answer'
    if set(value)!=set(config.REGIONS) or value[-1]!='answer':
        raise ValueError('five nonempty disjoint exhaustive regions required')
    return value

def describe(instance,row):
    d=original.describe(instance,row)
    d['intervention_regions']=groups(d)
    return d

def rotations(row):
    n=len(row['choices'])
    for shift in range(n):
        order=list(range(shift,n))+list(range(shift))
        view=copy.deepcopy(row)
        view['choices']=[row['choices'][j] for j in order]
        view['gold_slot']=None if row['gold_slot'] is None else order.index(row['gold_slot'])
        view['prompt']=(view['question'].strip()+''.join(' '+chr(97+j)+') '+c.strip() for j,c in enumerate(view['choices']))).strip()
        yield shift,order,view

def inventory(row):
    return [*('clean/'+k for k in config.CLEAN),'silence/full','silence/early',
        *(f'rotation_{s:02d}/{k}' for s in range(1,len(row['choices'])) for k in ('full','early'))]
