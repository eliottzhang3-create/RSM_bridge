"""One block3-trainable raw1500 encoding, unchanged P1/native50, explicit local30 context."""
import torch
from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
from .repool import frame_mask


def prepare_inputs(native,batch):
    audio_features=batch['audio_features_batch']
    assignment=batch['metadata_batch'][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]
    count=batch['post_audio_tokens_batch']['input_ids'].shape[0]
    # Both native50/P1 and raw RePool paths backpropagate into block3.
    # Frozen encoder output norm/pooler retain derivatives; never detach raw.
    raw,native_raw_mask=native.audio_encoder.encoder(audio_features)
    fifty,fifty_mask=native.audio_encoder.pooler(raw,native_raw_mask)
    valid_frames=frame_mask(batch['audio_valid_samples'],raw.device)
    if fifty.shape[1:]!=(50,384) or not bool((fifty_mask==1).all()):raise ValueError('native50 branch changed')
    projected,fifty_mask=native.projector(fifty,fifty_mask)
    pre=batch['pre_audio_tokens_batch'];post=batch['post_audio_tokens_batch']
    embeds,mask,labels=native._combine_embeds_for_lm_input(projected,fifty_mask,batch['metadata_batch'],
        native.text_model.get_embeddings_from_tokens(pre['input_ids']),pre['attention_mask'],post,
        native.text_model.get_embeddings_from_tokens(post['input_ids']),post['attention_mask'],
        batch['response_mask_batch'],None)
    query=batch['post_query_regions_batch']
    if query.dtype!=torch.long or query.shape!=post['input_ids'].shape:raise ValueError('invalid prompt query regions')
    if bool(((query>=-1)&batch['response_mask_batch'].bool()).any()):raise ValueError('answer tokens cannot query audio')
    if bool(((query>=-1)&~post['attention_mask'].bool()).any()):raise ValueError('padding cannot query audio')
    regions=torch.full_like(mask,-2,dtype=torch.long)
    positions=torch.zeros((raw.shape[0],50),device=raw.device,dtype=torch.long)
    if assignment.dtype!=torch.long or assignment.shape!=(raw.shape[0],):raise ValueError('invalid audio assignment')
    for b in range(count):
        segments=(assignment==b).nonzero(as_tuple=True)[0]
        if not segments.numel():raise ValueError('every sample requires audio')
        offset=int(pre['attention_mask'][b].sum())+1
        for j,s in enumerate(segments):positions[s]=offset+51*j+torch.arange(50,device=raw.device)
        prefix=offset+51*segments.numel()
        n=int(post['attention_mask'][b].sum())
        regions[b,prefix:prefix+n]=query[b,post['attention_mask'][b].bool()]
    return dict(inputs_embeds=embeds,attention_mask=mask,labels=labels,use_cache=False,
        audio_raw=raw,audio_valid_frames=valid_frames,audio_average=fifty,
        audio_assignment=assignment,audio_positions=positions,query_regions=regions)


def forward(native,batch):
    return native.text_model.model(**prepare_inputs(native,batch))
