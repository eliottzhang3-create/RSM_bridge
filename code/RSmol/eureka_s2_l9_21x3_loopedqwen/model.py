"""Frozen native Eureka frontend, recurrent Qwen3 and answer-only BF16 SFT."""
from __future__ import annotations
from types import SimpleNamespace
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from .adapters import AdapterConfig,LoRALinear,expected_parameters
from .contract import CORE_START,CORE_END,PHYSICAL_LAYERS,SCHEDULE,digest
from .recurrent import RecurrentDecoder,install

ADAPTER_PREFIX = 'eureka.backbone.model.adapters.'


def trainable_name(name):
    return name.startswith(ADAPTER_PREFIX) or (name.startswith('eureka.backbone.model.layers.') and
        name.endswith(('.lora_a','.lora_b','.pass_delta','.rem_delta')))


def parameter_group(name):
    if not trainable_name(name):
        return 'frozen'
    return 'no_decay' if any(s in name for s in
        ('.norm','g_state','g_mix','gamma','delta_kappa','dkappa_','pass_delta','rem_delta')) else 'other'


def autocast(device):
    return torch.autocast(torch.device(device).type,dtype=torch.bfloat16)


class TrainingModel(nn.Module):
    def __init__(self,eureka,cfg=AdapterConfig()):
        super().__init__()
        self.eureka = eureka.to(dtype=torch.bfloat16)
        eureka.requires_grad_(False)
        self._original_parameter_ids = {id(p) for p in eureka.parameters()}
        eureka.backbone.gradient_checkpointing_disable()
        install(eureka.backbone,cfg)
        self.train()
        self.audit()

    def train(self,mode=True):
        super().train(mode)
        self.eureka.eval()
        decoder = self.eureka.backbone.model
        decoder.adapters.train(mode)
        for m in decoder.layers.modules():
            if isinstance(m,LoRALinear):
                m.train(mode);m.base.eval()
        return self

    def audit(self):
        decoder = self.eureka.backbone.model
        if not isinstance(decoder,RecurrentDecoder) or len(decoder.layers) != PHYSICAL_LAYERS:
            raise ValueError('complete 28-layer recurrent decoder required')
        counts = dict(original_trainable=0,adapters=0,lora=0,frozen=0)
        ids = set()
        for name,p in self.named_parameters():
            expected = trainable_name(name)
            if p.requires_grad != expected or p.dtype != (torch.float32 if expected else torch.bfloat16):
                raise ValueError(f'trainability/master dtype differs: {name}')
            if expected and id(p) in self._original_parameter_ids:
                raise ValueError(f'original parameter unfrozen: {name}')
            ids.add(id(p))
            counts['adapters' if name.startswith(ADAPTER_PREFIX) else 'lora' if expected else 'frozen'] += p.numel()
        if not self._original_parameter_ids.issubset(ids) or len({id(x) for x in decoder.layers}) != 28:
            raise ValueError('original parameters/physical layer sharing changed')
        cfg = decoder.adapter_config
        coda_end = CORE_END+min(cfg.coda_lora_layers,7)
        for i,block in enumerate(decoder.layers):
            if block.self_attn.layer_idx != i:
                raise ValueError('physical Qwen3 layer identity changed')
            wrappers = [m for m in block.modules() if isinstance(m,LoRALinear)]
            if len(wrappers) != (6 if CORE_START <= i < coda_end else 0):
                raise ValueError('wrong LoRA target inventory')
            if any(m.conditioned != (i < CORE_END) or m._context != (False,None,None) for m in wrappers):
                raise ValueError('LoRA conditioning/context differs')
        expected = expected_parameters(decoder.config.hidden_size,decoder.config.intermediate_size,
            decoder.layers[CORE_START].self_attn.k_proj.out_features,cfg)
        if counts['adapters'] != expected['workspace_entry']+expected['mixers13'] or counts['lora'] != sum(
                v for k,v in expected.items() if 'lora' in k):
            raise ValueError('new parameter count differs from architecture')
        if self.eureka.get_input_embeddings().weight is not self.eureka.get_output_embeddings().weight:
            raise ValueError('published embedding/head tie lost')
        for name,m in self.eureka.named_modules():
            if m.training and not isinstance(m,LoRALinear) and not name.startswith('backbone.model.adapters'):
                raise ValueError(f'original module left eval mode: {name}')
        if decoder.config.use_cache or self.eureka.backbone.is_gradient_checkpointing:
            raise ValueError('training cache/recomputation policy differs')
        return {**counts,'new_total':counts['adapters']+counts['lora']}

    def prepare_inputs(self,batch):
        ids,types,mask = (batch[k] for k in ('input_ids','token_type_ids','attention_mask'))
        if ids.shape[0] != 1 or ids.shape != types.shape or ids.shape != mask.shape or not bool(mask.bool().all()):
            raise ValueError('one unpadded native sample per training microbatch required')
        if not bool((types == 3).any()) or ids.shape[1] > self.eureka.config.max_position_embeddings:
            raise ValueError('native audio/context invalid')
        with torch.no_grad():
            embeds = self.eureka.backbone.model.embed_tokens(ids)
            features = self.eureka.audio_encoder(mel_batch=batch['mel_batch_list'].to(torch.bfloat16))
            real_frames = int((types == 3).sum())
            features = features[:,:real_frames*4,:]
            if features.shape[1] != real_frames*4:
                raise ValueError('audio feature/token count differs')
            embeds = self.eureka._audio_embedding_forward(types,embeds,features)
        return dict(inputs_embeds=embeds.detach(),attention_mask=mask,use_cache=False)

    def loss_from_hidden(self,hidden,labels):
        # Select supervised predecessor positions before the 151936-way head.
        # This is exactly masked shifted CE, without materializing prompt logits.
        targets = labels[:,1:]
        valid = targets != -100
        if not bool(valid.any()):
            raise ValueError('sample has no answer/EOS supervision')
        states,targets = hidden[:,:-1][valid],targets[valid]
        total = torch.zeros((),device=hidden.device,dtype=torch.float32)
        for start in range(0,targets.numel(),64):
            logits = self.eureka.backbone.lm_head(states[start:start+64])
            total = total+F.cross_entropy(logits.float(),targets[start:start+64],reduction='sum')
        return total/targets.numel()

    def forward(self,batch):
        with autocast(batch['input_ids'].device):
            hidden = self.eureka.backbone.model(**self.prepare_inputs(batch)).last_hidden_state
            loss = self.loss_from_hidden(hidden,batch['labels'])
        if loss.dtype != torch.float32 or not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite/non-FP32 answer-only loss')
        return loss


def build(args,device):
    from eureka_audio import assets,common
    from eureka_audio.model import EurekaAudioConfig,EurekaSDPA,attention_audit
    common.offline()
    if torch.device(device).type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('allocated training GPU must support BF16')
    report = assets.check(args.model_dir,payload_hashes=torch.device(device).type == 'cpu')
    cfg = EurekaAudioConfig.from_pretrained(str(args.model_dir),local_files_only=True)
    native,info = EurekaSDPA.from_pretrained(str(args.model_dir),config=cfg,torch_dtype=torch.bfloat16,
        local_files_only=True,output_loading_info=True)
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs') or set(
            info.get('unexpected_keys',[]))-set(report['coverage']['allowed_unused_keys']):
        raise ValueError(f'published checkpoint loading failed: {info}')
    native.eval()
    for n,p in native.named_parameters():
        if not bool(torch.isfinite(p).all()):
            raise ValueError(f'nonfinite original checkpoint parameter: {n}')
    report.update(loading_info=info,head_aliases=assets.compare_heads(args.model_dir,native),
                  attention=attention_audit(native))
    processor = assets.processor_check(args.model_dir)
    torch.manual_seed(1234)  # Identical new adapters on CPU preflight and every rank.
    # Move the original model before recording its Parameter identities and
    # constructing the optimizer; device conversion must not invalidate IDs.
    wrapped = TrainingModel(native.to(device))
    counts = wrapped.audit()
    if counts['new_total'] != 18340928:
        raise ValueError('production Eureka trainable count differs')
    instance = SimpleNamespace(model=wrapped.eureka,processor=processor,model_dir=Path(args.model_dir))
    return wrapped,instance,{**report,'trainability':counts,'adapter_config':AdapterConfig().to_dict()}


def frozen_digest(model):
    entries = {}
    for n,v in model.state_dict().items():
        if trainable_name(n):
            continue
        h = hashlib.sha256()
        flat = v.detach().contiguous().view(-1)
        for start in range(0,flat.numel(),1024*1024):
            h.update(flat[start:start+1024*1024].cpu().view(torch.uint8).numpy().tobytes())
        entries[n] = dict(shape=list(v.shape),dtype=str(v.dtype),sha256=h.hexdigest())
    return digest(entries)


def gradient_audit(model,detailed=False):
    gradients,roles = [],{}
    for n,p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise ValueError(f'frozen parameter has a gradient: {n}')
            continue
        if p.grad is None or p.grad.dtype != torch.float32:
            raise ValueError(f'missing/non-FP32 new parameter gradient: {n}')
        gradients.append(p.grad)
        if detailed:
            roles[n] = float(p.grad.norm())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)) or (detailed and not float(norm) > 0):
        raise ValueError('nonfinite/all-zero added gradients; optimizer not advanced')
    return dict(l2=float(norm),dtype='float32',roles=roles if detailed else None)


def source_probe(model,batch):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
    decoder = model.eureka.backbone.model
    with torch.no_grad(),autocast(batch['input_ids'].device):
        inputs = model.prepare_inputs(batch)
        # All LoRA contexts are inactive outside calls. Native HF single pass is
        # an independent reference even after trained adapters were restored.
        original = Qwen3Model.forward(decoder,**inputs).last_hidden_state
        single = decoder(**inputs,num_passes=1).last_hidden_state
        if not torch.equal(original,single):
            raise ValueError('native HF / recurrent T1 same-shape identity failed')
        initial = all(not bool(torch.count_nonzero(p)) for n,p in model.named_parameters() if p.requires_grad
            and any(s in n for s in ('g_state','g_mix','gamma','kappa','lora_b','pass_delta','rem_delta')))
        triple = decoder(**inputs).last_hidden_state
        if initial and not torch.equal(single,triple):
            raise ValueError('zero-initialized T3 / native single-pass same-shape identity failed')
        loss = model.loss_from_hidden(triple,batch['labels'])
    if decoder.last_layer_trace != SCHEDULE or decoder.last_entry_trace != ((2,0,1),(3,1,0)) or len(
            decoder.last_mixer_trace) != 26 or decoder.last_final_norm_calls != 1:
        raise ValueError('source probe schedule/entry/mixer/final norm differs')
    model.audit()
    return dict(status='PASS',native_T1_equal=True,initial_T3_equal=True if initial else 'TRAINED_ADAPTERS',
                loss=float(loss),logical_layers=54,entry_calls=2,
                mixer_calls=26,final_norm_calls=1,prompt_and_audio_supervision=False)
