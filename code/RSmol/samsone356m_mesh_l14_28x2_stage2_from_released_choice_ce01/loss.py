"""Native generation CE plus sample-mean CE over the four first-letter logits."""
import torch
from torch.nn import functional as F
from .contract import CHOICE_WEIGHT,LOSS_METRIC_NAMES


def first_letter_logits(logits,attention,batch):
    if logits.ndim!=3 or logits.dtype!=torch.float32 or attention.shape!=logits.shape[:2]:
        raise ValueError('full-sequence FP32 logits and aligned attention required')
    post=batch['post_audio_tokens_batch'];response=batch['response_mask_batch']
    meta=batch.get('choice',{});ids=meta.get('token_ids');gold=meta.get('gold_index');start=meta.get('first_target_post')
    size=logits.shape[0]
    if (not all(torch.is_tensor(x) for x in (ids,gold,start)) or ids.shape!=(size,4)
            or gold.shape!=(size,) or start.shape!=(size,)
            or any(x.dtype!=torch.long for x in (ids,gold,start))):
        raise ValueError('explicit four candidate IDs/gold index/first target metadata required')
    if (bool((ids<0).any()) or bool((ids>=logits.shape[-1]).any()) or bool((gold<0).any())
            or bool((gold>=4).any()) or bool((ids.sort(-1).values.diff(dim=-1)==0).any())):
        raise ValueError('invalid candidate/gold inventory')
    if response.shape!=post['attention_mask'].shape or response.shape!=post['input_ids'].shape:
        raise ValueError('post/response masks differ')
    valid=post['attention_mask'].bool();targets=response.bool() & valid
    if (not bool(((response==0)|(response==1)).all()) or bool((response.bool() & ~valid).any())
            or not bool((targets.sum(-1)>=2).all()) or bool((start<=0).any())
            or bool((start>=valid.sum(-1)-1).any())):
        raise ValueError('full answer plus EOS supervision required')
    positions=torch.arange(response.shape[1],device=logits.device)[None,:]
    expected=(positions>=start[:,None]) & valid
    if not torch.equal(targets,expected):raise ValueError('first target does not match contiguous answer mask')
    rows=torch.arange(size,device=logits.device)
    first=attention.sum(-1)-targets.sum(-1)
    if (not torch.equal(first,52+start) or not torch.equal(attention.sum(-1),52+valid.sum(-1))
            or not bool((first>0).all()) or not bool((first<logits.shape[1]).all())
            or bool(batch['pre_audio_tokens_batch']['attention_mask'].any())):
        raise ValueError('native SEP/audio50/SEP/first-letter offset mismatch')
    if (not torch.equal(post['input_ids'][rows,start],ids.gather(1,gold[:,None]).squeeze(1))
            or not bool((post['input_ids'][rows,valid.sum(-1)-1]==0).all())):
        raise ValueError('explicit gold token or EOS differs from teacher forcing labels')
    # logits[p-1] predicts label[p], before any gold answer is visible.
    return logits[rows,first-1],ids,gold,targets.sum()


def objective(output,attention,batch,weight=CHOICE_WEIGHT):
    z,ids,gold,tokens=first_letter_logits(output.logits,attention,batch)
    selected=z.gather(1,ids)
    choice=F.cross_entropy(selected,gold,reduction='mean')
    generation=output.loss
    if generation.ndim or generation.dtype!=torch.float32:
        raise ValueError('native scalar FP32 generation token-mean CE required')
    total=generation+weight*choice
    if not bool(torch.isfinite(torch.stack((generation,choice,total))).all()):
        raise ValueError('nonfinite generation/choice objective; optimizer not advanced')
    with torch.no_grad():
        # All diagnostics share exactly the same examples and first-letter
        # logits. mean(-log P(C)) is not -log(mean P(C)).
        full_lse=torch.logsumexp(z,-1);choice_lse=torch.logsumexp(selected,-1)
        zy=selected.gather(1,gold[:,None]).squeeze(1)
        letter=full_lse-zy;restricted=choice_lse-zy
        log_mass=choice_lse-full_lse
        predicted=z.argmax(-1);target=ids.gather(1,gold[:,None]).squeeze(1)
        values=(generation.detach(),choice.detach(),weight*choice.detach(),total.detach(),
            letter.mean(),(-log_mass).mean(),log_mass.exp().mean(),
            (selected.argmax(-1)==gold).float().mean(),(predicted==target).float().mean(),
            (predicted[:,None]==ids).any(-1).float().mean(),
            (letter-restricted+log_mass).abs().mean())
        metrics=torch.stack(values).double()
        if len(values)!=len(LOSS_METRIC_NAMES) or not bool(torch.isfinite(metrics).all()):
            raise ValueError('invalid choice diagnostics')
        counts=torch.stack((tokens.new_tensor(z.shape[0]),tokens)).long()
    return total,metrics,counts
