"""Explicit tiny S2-shaped batches and an independent mathematical objective."""
import importlib
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from test_samsone356m_s2_full_finetune import tiny_bundle as native_bundle,tokenizer_files
from samsone_spri_nonloop_gradient_reference import batch as old_batch

PACKAGES={'baseline':'samsone356m_nonloop_stage2_from_released_choice_ce01',
          'mesh':'samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01'}


def batch(post,gold=0):
    post=list(post);post[1]=55+gold
    value=old_batch(post)
    value['choice']=dict(token_ids=torch.tensor([[55,56,57,58]]),gold_index=torch.tensor([gold]),first_target_post=torch.tensor([1]))
    return value


def tiny_bundle(text,variant):
    native,instance,audit=native_bundle(text,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    if variant=='mesh':importlib.import_module(PACKAGES[variant]+'.recurrent').install(native.text_model.model)
    model=importlib.import_module(PACKAGES[variant]+'.model').TrainingModel(native)
    return model,instance,audit


def independent(wrapped,b):
    # Actual native label capture independently locates the causal readout.
    labels={}
    lm=wrapped.audio_lm.text_model.model
    handle=lm.register_forward_pre_hook(lambda _m,_a,kw:labels.update(labels=kw['labels']),with_kwargs=True)
    try:output,mask=wrapped.audio_lm(**{k:v for k,v in b.items() if k!='choice'},max_tokens=None)
    finally:handle.remove()
    target=labels['labels'];active=target.ne(-100)
    native_ce=F.cross_entropy(output.logits[:,:-1].reshape(-1,output.logits.shape[-1]),target[:,1:].reshape(-1),ignore_index=-100)
    first=active.long().argmax(-1);rows=torch.arange(first.shape[0])
    z=output.logits[rows,first-1];ids=b['choice']['token_ids'];gold=b['choice']['gold_index']
    selected=z[rows[:,None],ids]
    terms=[]
    for i in range(z.shape[0]):
        numerator=selected[i,gold[i]]
        # Independent explicit exp/log on deliberately ordinary fixture logits.
        terms.append(torch.log(torch.exp(selected[i]).sum())-numerator)
    choice=torch.stack(terms).mean()
    return native_ce+.1*choice,dict(gen=native_ce,choice=choice,z=z,first=first,labels=target,output=output,attention=mask)


def published_fixture(text,path):
    native,_,_=native_bundle(text,wrap=False)
    state={'audio_lm.'+n:p.bfloat16() if p.is_floating_point() else p for n,p in native.state_dict().items()}
    torch.save(dict(state_dict=state,optimizer={'must_not_restore':True}),path)
    return state


def fixture_constructor(args,**kw):
    from samsone_stage1.runtime import load_checkpoint
    native,instance,audit=native_bundle(args.text_model_dir,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    load_checkpoint(native,args.checkpoint)
    from samsone_stage1.common import file_sha
    return instance,dict(audit,checkpoint_sha256=file_sha(args.checkpoint))


def build_fixture(text,path,variant):
    from unittest.mock import patch
    package=PACKAGES[variant];c=importlib.import_module(package+'.contract');m=importlib.import_module(package+'.model')
    init=importlib.import_module(package+'.initialization')
    with patch.object(init,'construct',side_effect=fixture_constructor),patch.object(c,'PUBLISHED_SHA256',c.identity(path)['sha256']):
        return m.build(SimpleNamespace(checkpoint=path,text_model_dir=str(text)),torch.device('cpu'))
