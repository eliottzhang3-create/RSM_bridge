"""One frozen Whisper call, unchanged native50, separate masked150 and native CE."""
import torch
from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
from .acoustic import pool_acoustic,pack_segments


def prepare_inputs(native,batch):
    audio_features=batch['audio_features_batch']
    assignment=batch['metadata_batch'][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]
    count=batch['post_audio_tokens_batch']['input_ids'].shape[0]
    with torch.no_grad():
        raw,native_raw_mask=native.audio_encoder.encoder(audio_features)
        # Preserve the published branch, including its original all-valid mask.
        fifty,fifty_mask=native.audio_encoder.pooler(raw,native_raw_mask)
        high,high_mask=pool_acoustic(raw,batch['audio_valid_samples'])
        acoustic,acoustic_mask=pack_segments(high,high_mask,assignment,count)
    if fifty.shape[1:]!=(50,384) or not bool((fifty_mask==1).all()):raise ValueError('native50 branch changed')
    projected,fifty_mask=native.projector(fifty,fifty_mask)
    pre=batch['pre_audio_tokens_batch'];post=batch['post_audio_tokens_batch']
    embeds,mask,labels=native._combine_embeds_for_lm_input(projected,fifty_mask,batch['metadata_batch'],
        native.text_model.get_embeddings_from_tokens(pre['input_ids']),pre['attention_mask'],post,
        native.text_model.get_embeddings_from_tokens(post['input_ids']),post['attention_mask'],
        batch['response_mask_batch'],None)
    query=batch['post_option_mask_batch']
    if query.dtype!=torch.bool or query.shape!=post['input_ids'].shape:raise ValueError('invalid prompt option mask')
    if bool((query&batch['response_mask_batch'].bool()).any()):raise ValueError('answer tokens cannot query audio')
    if bool((query&~post['attention_mask'].bool()).any()):raise ValueError('padding cannot query audio')
    options=torch.zeros_like(mask,dtype=torch.bool)
    for b in range(count):
        prefix=int(pre['attention_mask'][b].sum())+1+51*int((assignment==b).sum())
        n=int(post['attention_mask'][b].sum())
        options[b,prefix:prefix+n]=query[b,post['attention_mask'][b].bool()]
    return dict(inputs_embeds=embeds,attention_mask=mask,labels=labels,use_cache=False,
        acoustic_features=acoustic,acoustic_mask=acoustic_mask,option_mask=options)


def forward(native,batch):
    return native.text_model.model(**prepare_inputs(native,batch))
