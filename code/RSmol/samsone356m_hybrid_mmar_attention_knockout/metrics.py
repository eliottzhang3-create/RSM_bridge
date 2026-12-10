"""Preserve valid-label scoring; name gold margin separately from legacy top-two gap."""
import math
from samsone356m_attention_knockout.metrics import softmax,bootstrap,validate as old_validate,decision as old_decision


def decision(logits,record):
    value=old_decision(logits,record)
    value['top_two_gap']=value.pop('margin')
    z=value['logits'];gold=record['gold_index'];valid=[i for i,v in enumerate(z) if v is not None]
    value['gold_margin']=z[gold]-max(z[i] for i in valid if i!=gold)
    maximum=max(z[i] for i in valid)
    value['gold_nll']=maximum+math.log(sum(math.exp(z[i]-maximum) for i in valid))-z[gold]
    logz=maximum+math.log(sum(math.exp(z[i]-maximum) for i in valid))
    value['option_entropy_normalized']=-sum(value['probabilities'][i]*(z[i]-logz) for i in valid)/math.log(len(valid))
    return value


def validate(value,record):
    old_validate(value,record)
    for key in ('gold_margin','gold_nll','option_entropy_normalized','top_two_gap'):
        if not isinstance(value.get(key),(int,float)) or not math.isfinite(value[key]):raise ValueError('invalid '+key)
