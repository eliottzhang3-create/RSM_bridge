"""Instance-local HF input preparation for full-prefix, raw no-cache generation."""
import torch
from transformers.models.llama.modeling_llama import LlamaForCausalLM


class RawNoCacheCausalLM(LlamaForCausalLM):
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
            attention_mask=None, inputs_embeds=None, **kwargs):
        # HF4.54 forces use_cache=True for initial inputs_embeds. Rebuild the
        # original audio/text prefix plus every generated token instead; the
        # decoder never receives a cache or changes the mathematical forward.
        if inputs_embeds is not None:
            generated = self.get_input_embeddings()(input_ids)
            full = torch.cat((inputs_embeds, generated), dim=1)
            value = dict(inputs_embeds=full)
            length = full.shape[1]
        else:
            value = dict(input_ids=input_ids)
            length = input_ids.shape[1]
        if attention_mask is None or attention_mask.shape != (input_ids.shape[0], length):
            raise ValueError('raw generation requires original complete prefix and full attention mask')
        positions = attention_mask.long().cumsum(-1)-1
        positions.masked_fill_(attention_mask==0, 1)
        value.update(attention_mask=attention_mask, position_ids=positions,
            cache_position=torch.arange(length, device=input_ids.device),
            use_cache=False, past_key_values=None)
        if 'logits_to_keep' in kwargs:
            value['logits_to_keep'] = kwargs['logits_to_keep']
        return value


def install(lm):
    if type(lm) is not LlamaForCausalLM:
        raise ValueError('raw generation adapter requires the native local LlamaForCausalLM')
    parameters = {n:id(p) for n,p in lm.named_parameters()}
    lm.__class__ = RawNoCacheCausalLM
    if parameters != {n:id(p) for n,p in lm.named_parameters()}:
        raise ValueError('raw generation changed Parameter objects')
    return lm
