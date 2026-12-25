"""One Whisper call with block3 gradients, unchanged native50/P1/native CE."""
import torch


def prepare_inputs(native,batch):
    audio_features=batch['audio_features_batch']
    # Frozen prefix builds no graph. Block3, frozen output norm and pooling
    # retain the native derivative path; do not detach or use global no_grad.
    raw,native_raw_mask=native.audio_encoder.encoder(audio_features)
    fifty,fifty_mask=native.audio_encoder.pooler(raw,native_raw_mask)
    if fifty.shape[1:]!=(50,384) or not bool((fifty_mask==1).all()):raise ValueError('native50 branch changed')
    projected,fifty_mask=native.projector(fifty,fifty_mask)
    pre=batch['pre_audio_tokens_batch'];post=batch['post_audio_tokens_batch']
    embeds,mask,labels=native._combine_embeds_for_lm_input(projected,fifty_mask,batch['metadata_batch'],
        native.text_model.get_embeddings_from_tokens(pre['input_ids']),pre['attention_mask'],post,
        native.text_model.get_embeddings_from_tokens(post['input_ids']),post['attention_mask'],
        batch['response_mask_batch'],None)
    return dict(inputs_embeds=embeds,attention_mask=mask,labels=labels,use_cache=False)


def forward(native,batch):
    return native.text_model.model(**prepare_inputs(native,batch))
