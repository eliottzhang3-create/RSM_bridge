"""Frozen native Eureka frontend, nested Qwen3 LoRA and native BF16 SFT."""
from __future__ import annotations
from types import SimpleNamespace
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from .adapters import AdapterConfig,MultiLoRALinear,LoRABank,LORA_TARGETS,expected_parameters
from .contract import PHYSICAL_LAYERS,INNER_LAYERS,CORE_START,CORE_END,BLOCK_SCHEDULE,ATTENTION_SCHEDULE,digest
from .decoder import HybridDecoder,install,causal_mask

def trainable_name(name):
    return name.startswith('eureka.backbone.model.adapters.') or (
        name.startswith('eureka.backbone.model.layers.') and '.banks.' in name and name.endswith(('.lora_a','.lora_b')))


def parameter_group(name):
    if not trainable_name(name):
        return 'frozen'
    return 'no_decay' if any(s in name for s in ('.adapters.norm.','beta_logits','step_embedding','inner_gate_logits')) else 'other'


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
            if isinstance(m,MultiLoRALinear):
                m.train(mode);m.base.eval()
        return self

    def audit(self):
        decoder = self.eureka.backbone.model
        if not isinstance(decoder,HybridDecoder) or len(decoder.layers) != PHYSICAL_LAYERS:
            raise ValueError('full Eureka hybrid Qwen3-28 required')
        counts = dict(original_trainable=0,primary_lora=0,outer_lora=0,inner_lora=0,reentry_norm_step_beta=0,inner_gates=0,frozen=0)
        ids = set()
        for name,p in self.named_parameters():
            expected = trainable_name(name)
            if p.requires_grad != expected or p.dtype != (torch.float32 if expected else torch.bfloat16):
                raise ValueError(f'trainability/master dtype differs: {name}')
            if expected and id(p) in self._original_parameter_ids:
                raise ValueError(f'original parameter unfrozen: {name}')
            ids.add(id(p))
            role = ('primary_lora' if '.banks.primary.' in name else 'outer_lora' if '.banks.outer_g2.' in name
                else 'inner_lora' if '.banks.inner.' in name else 'inner_gates' if '.inner_gate_logits.' in name
                else 'reentry_norm_step_beta' if name.startswith('eureka.backbone.model.adapters.') else 'frozen')
            counts[role] += p.numel()
        if not self._original_parameter_ids.issubset(ids) or len({id(x) for x in decoder.layers}) != 28:
            raise ValueError('original Parameter/layer identity changed')
        banks = set()
        for i,block in enumerate(decoder.layers):
            if block.self_attn.layer_idx != i:
                raise ValueError('physical layer ID changed')
            wrappers = [m for m in block.modules() if isinstance(m,MultiLoRALinear)]
            if len(wrappers) != 7:
                raise ValueError('seven projections per physical layer required')
            for parent,name in LORA_TARGETS:
                wrapper = getattr(getattr(block,parent),name)
                expected_banks = {'primary'}
                if CORE_START <= i < CORE_END:expected_banks.add('outer_g2')
                if i in INNER_LAYERS and parent == 'self_attn':expected_banks.add('inner')
                if not isinstance(wrapper,MultiLoRALinear) or set(wrapper.banks) != expected_banks or wrapper.active_bank != 'primary':
                    raise ValueError('wrong or leaked LoRA bank')
                for bank in wrapper.banks.values():
                    if id(bank) in banks:raise ValueError('repeat banks must not share Parameters')
                    banks.add(id(bank))
                for name,bank in wrapper.banks.items():
                    prefix = 'primary' if name == 'primary' else 'outer' if name == 'outer_g2' else 'inner'
                    cfg = decoder.adapter_config
                    rank,alpha,dropout = (getattr(cfg,prefix+'_'+key) for key in ('rank','alpha','dropout'))
                    if (bank.lora_a.shape != (rank,wrapper.in_features)
                            or bank.lora_b.shape != (wrapper.out_features,rank)
                            or bank.scale != alpha/rank or bank.dropout.p != dropout):
                        raise ValueError('LoRA bank shape/scale/dropout differs from saved config')
        expected = expected_parameters(decoder.config.hidden_size,decoder.config.intermediate_size,
            decoder.layers[0].self_attn.k_proj.out_features,decoder.adapter_config)
        if any(counts[k] != v for k,v in expected.items()):
            raise ValueError('hybrid trainable parameter inventory differs')
        if (set(decoder.adapters.inner_gate_logits) != {str(i) for i in INNER_LAYERS}
                or any(p.shape != (1,1,decoder.config.hidden_size) for p in
                    [decoder.adapters.beta_logits,decoder.adapters.step_embedding,*decoder.adapters.inner_gate_logits.values()])):
            raise ValueError('inner/outer gate and step inventory differs')
        if self.eureka.get_input_embeddings().weight is not self.eureka.get_output_embeddings().weight:
            raise ValueError('original embedding/head tie lost')
        allowed_training = set()
        for m in decoder.layers.modules():
            if isinstance(m,MultiLoRALinear):
                allowed_training.add(id(m))
                for bank in m.banks.values():allowed_training.update(id(x) for x in bank.modules())
                allowed_training.add(id(m.banks))
        allowed_training.update(id(m) for m in decoder.adapters.modules())
        if any(m.training and id(m) not in allowed_training for m in self.eureka.modules()):
            raise ValueError('an original module left eval mode')
        if decoder.config.use_cache or self.eureka.backbone.is_gradient_checkpointing:
            raise ValueError('external cache/recomputation policy changed')
        return {**counts,'new_total':sum(expected.values())}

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
        p,o = int(batch['answer_start'].item()),int(batch['options_start'].item())
        supervised = torch.where(batch['labels'][0] != -100)[0]
        if not 0 < o < p or len(supervised) < 2 or int(supervised[0]) != p+1 or int(supervised[-1]) != ids.shape[1]-1:
            raise ValueError('options/readout/answer supervision boundaries differ')
        if not bool((batch['labels'][0,:p+1] == -100).all()) or not torch.equal(supervised,torch.arange(p+1,ids.shape[1],device=ids.device)):
            raise ValueError('only complete contiguous answer+EOS may be supervised')
        return dict(inputs_embeds=embeds.detach(),attention_mask=mask,use_cache=False,options_start=o,answer_start=p)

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
    if counts['new_total'] != 28856320:
        raise ValueError('production Eureka trainable count differs')
    instance = SimpleNamespace(model=wrapped.eureka,processor=processor,model_dir=Path(args.model_dir))
    return wrapped,instance,{**report,'trainability':counts,'adapter_config':AdapterConfig().to_dict(),'primary_initialization_sha256':primary_digest(wrapped)}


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


def primary_digest(model):
    entries = {}
    for name,p in model.named_parameters():
        if '.banks.primary.' in name:
            entries[name.replace('.banks.primary.','.')] = hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    return digest(entries)


def source_probe(model,batch):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
    decoder = model.eureka.backbone.model
    with torch.no_grad(),autocast(batch['input_ids'].device):
        inputs = model.prepare_inputs(batch)
        args = {k:v for k,v in inputs.items() if k not in ('options_start','answer_start')}
        width = args['inputs_embeds'].shape[1]
        mask = causal_mask(width,0,args['inputs_embeds'].device,args['inputs_embeds'].dtype)
        # Exact same causal mask representation for the structural control.
        native = Qwen3Model.forward(decoder,**{**args,'attention_mask':{'full_attention':mask}}).last_hidden_state
        plain = decoder(**inputs,extra_paths=False).last_hidden_state
        if not torch.equal(native,plain):
            raise ValueError('disabled-extra-path control differs from native Qwen3 primary')
        output = decoder(**inputs).last_hidden_state
        if not bool(torch.isfinite(output).all()):raise ValueError('nonfinite hybrid output')
        loss = model.loss_from_hidden(output,batch['labels'])
    if decoder.last_layer_trace != BLOCK_SCHEDULE or decoder.last_attention_trace != ATTENTION_SCHEDULE or decoder.last_final_norm_calls != 1:
        raise ValueError('hybrid source probe trajectory differs')
    model.audit()
    return dict(status='PASS',disabled_paths_native_equal=True,loss=float(loss),block_calls=37,
        attention_calls=44,ffn_calls=37,final_norm_calls=1,options_start=inputs['options_start'],answer_start=inputs['answer_start'])
