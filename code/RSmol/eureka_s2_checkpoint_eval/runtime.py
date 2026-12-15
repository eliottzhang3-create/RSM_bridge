"""Exact training-decoder full-prefix generation, native audio encoded once."""
import time
from eureka_audio import common
from . import registry


def prompt_tokens(processor,prompt):
    messages=[{'role':'user','content':[{'type':'audio_url','audio_url':{'url':'frozen.wav'}},
                                      {'type':'text','text':prompt}]}]
    text=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False,enable_thinking=False)
    marker='<|audio_start|><|audio_pad|><|audio_end|>'
    if text.count(marker)!=1 or not text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):
        raise ValueError('native nonthinking generation template differs from training')
    parts=[processor.tokenizer.encode(x,add_special_tokens=False) for x in text.split(marker)]
    return dict(template_text=text,before_audio=parts[0],after_audio=parts[1])


def audit_inputs(instance,catalog):
    tok=instance['processor'];values=[]
    context=instance['wrapped'].eureka.config.max_position_embeddings
    for row in catalog:
        detail=prompt_tokens(tok,row['prompt'])
        minimum=len(detail['before_audio'])+len(detail['after_audio'])+3
        if minimum+512>context:raise ValueError('native prompt plus generation exceeds context; no truncation')
        values.append(dict(id=row['id'],**detail))
    return dict(status='PASS',rows=len(catalog),sha256=common.sha(values),gold_used=False,
                extra_instruction=False,enable_thinking=False,context_limit=context)


def encode(instance,path,prompt):
    import torch
    from eureka_audio.inputs import NativeInputs
    native=instance['wrapped'].eureka;device=instance['device']
    prepared,detail=NativeInputs(instance['processor'],instance['model_dir']).prepare(path,prompt)
    expected=prompt_tokens(instance['processor'],prompt)
    n=detail['audio_tokens']
    if detail['prompt_token_ids']!=expected['before_audio']+[151669]+[151675]*n+[151670]+expected['after_audio']:
        raise ValueError('actual native multimodal input differs from indexed training template')
    ids=prepared['input_ids'].to(device);types=prepared['token_type_ids'].to(device)
    calls=[];handle=native.audio_encoder.register_forward_hook(lambda *_:calls.append(1))
    try:
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16):
            prefix=native.backbone.model.embed_tokens(ids)
            features=native.audio_encoder(mel_batch=prepared['mels'].to(device=device,dtype=torch.bfloat16))
            features=features[:,:n*4,:]
            if features.shape[1]!=n*4:raise ValueError('audio feature count differs')
            prefix=native._audio_embedding_forward(types,prefix,features)
    finally:handle.remove()
    if len(calls)!=1:raise ValueError('native encoder must run exactly once per generation')
    return prefix,ids,types.eq(3),detail


def next_logits(instance,prefix,audio_mask):
    import torch
    wrapped=instance['wrapped'];native=wrapped.eureka;decoder=native.backbone.model
    with torch.inference_mode(),torch.autocast(prefix.device.type,dtype=torch.bfloat16):
        args=dict(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device=prefix.device,dtype=torch.long),use_cache=False)
        if instance['key']=='loop':args['audio_mask']=audio_mask
        result=decoder(**args)
        logits=native.backbone.lm_head(result.last_hidden_state[:,-1]).float()
    if not bool(torch.isfinite(logits).all()) or result.past_key_values is not None:
        raise ValueError('nonfinite logits or unexpected external cache')
    spec=registry.MODELS[instance['key']]
    expected=(tuple(range(8))+tuple(range(8,22))*2+tuple(range(22,28))) if instance['key']=='loop' else tuple(range(28))
    trace=tuple(i for i,t in decoder.last_layer_trace) if instance['key']=='loop' else decoder.last_layer_trace
    if trace!=expected or decoder.last_final_norm_calls!=1:raise ValueError('final-exit decoder trajectory differs')
    if instance['key']=='loop':
        if decoder.last_adapter_trace!=tuple((i,t,('primary','pass2') if t==2 and 8<=i<22 else 'primary')
                for i,t in decoder.last_layer_trace):raise ValueError('additive LoRA trajectory differs')
        for i,t,q,a,width in decoder.last_cache_audit:
            if width!=prefix.shape[1] or a!=int(audio_mask.sum()) or q!=(width-a if t==2 else width):
                raise ValueError('Audio-only KV query inventory differs')
    return logits


def controls(instance,prefix,audio_mask):
    import torch
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
    with torch.inference_mode(),torch.autocast(prefix.device.type,dtype=torch.bfloat16):
        actual=next_logits(instance,prefix,audio_mask)
        decoder=instance['wrapped'].eureka.backbone.model
        args=dict(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device=prefix.device,dtype=torch.long))
        if instance['key']=='loop':state=decoder.two_exits(**args,audio_mask=audio_mask)[-1]
        else:state=Qwen3Model.forward(decoder,**args,use_cache=False).last_hidden_state
        ref=instance['wrapped'].eureka.backbone.lm_head(state[:,-1]).float()
        again=next_logits(instance,prefix,audio_mask)
    if not torch.equal(actual,ref) or not torch.equal(actual,again):
        raise ValueError('same-shape actual training/final-exit/repeat parity failed')
    return dict(status='PASS',training_forward_equal=True,repeat_equal=True,
                max_abs_error=float((actual-ref).abs().max()),external_cache=False)


def generate(instance,path,prompt,*,verify=False,limit=512):
    import torch
    from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
    if not 1<=limit<=512:raise ValueError('invalid internal generation limit')
    started=time.monotonic();prefix,ids,amask,detail=encode(instance,path,prompt)
    native=instance['wrapped'].eureka;context=native.config.max_position_embeddings
    if prefix.shape[1]+limit>context:raise ValueError('full recording+prompt+generation exceeds context; no truncation')
    evidence=controls(instance,prefix,amask) if verify else None
    result=[];lengths=[];first=None;penalty=RepetitionPenaltyLogitsProcessor(1.05)
    with torch.inference_mode(),torch.autocast(prefix.device.type,dtype=torch.bfloat16):
        for _ in range(limit):
            z=next_logits(instance,prefix,amask)
            if first is None:first=z.detach().cpu().clone()
            lengths.append(prefix.shape[1])
            token=penalty(ids,z).argmax(-1);value=int(token.item());result.append(value)
            if value==common.EOS:break
            ids=torch.cat((ids,token[:,None]),1)
            prefix=torch.cat((prefix,native.backbone.model.embed_tokens(token[:,None])),1)
            amask=torch.cat((amask,torch.zeros((1,1),device=amask.device,dtype=torch.bool)),1)
    filtered=[i for i in result if i<common.TOKENIZER_SIZE]
    value=dict(generated_text=instance['processor'].tokenizer.decode(filtered,skip_special_tokens=True),
        generated_token_ids=result,decoded_token_ids=filtered,filtered_token_count=len(result)-len(filtered),
        stop_reason='eos_token' if result[-1]==common.EOS else 'max_new_tokens',max_new_tokens=limit,
        input=detail,audio_encoder_calls=1,full_prefix_lengths=lengths,external_cache=False,
        blocks_per_forward=registry.MODELS[instance['key']]['blocks'],seconds=time.monotonic()-started)
    if verify:value.update(controls=evidence,_first_logits=first)
    return value
