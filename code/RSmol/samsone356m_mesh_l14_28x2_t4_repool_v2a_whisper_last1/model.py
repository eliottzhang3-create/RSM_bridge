"""FP32 trainability around the unchanged native AudioLM training forward."""
from __future__ import annotations

import torch
import re
from torch import nn

from .contract import TRACE, ROUTER_INIT_BIAS, LOGICAL_LAYERS

EMBEDDING_ALIASES = {"audio_lm.text_model." + name for name in
                     ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")}


def trainable_name(name):
    return (name.startswith(("audio_lm.projector.", "audio_lm.text_model.")) and name not in EMBEDDING_ALIASES) or name.startswith(AUDIO_PREFIX)


AUDIO_PREFIX='audio_lm.audio_encoder.encoder.encoder.layers.3.'


def whisper_encoder(native):
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    encoder=native.audio_encoder.encoder.encoder
    if not isinstance(encoder,WhisperEncoder) or len(encoder.layers)!=4:
        raise ValueError('T4 requires a four-block WhisperEncoder; only block3 is trainable')
    return encoder

def extra_name(name):return '.routers.' in name or '.repool.' in name


class TrainingModel(nn.Module):
    def __init__(self, audio_lm):
        super().__init__()
        self.audio_lm = audio_lm.float()
        self.context_limit = audio_lm.text_model.model.config.max_position_embeddings
        audio_lm.requires_grad_(False)
        for name,p in self.named_parameters():p.requires_grad_(trainable_name(name))
        # Native embedding and output head share this parameter; retain the
        # original tie and freeze both uses, as in the upstream freeze config.
        audio_lm.text_model.embedding_layer.weight.requires_grad_(False)
        audio_lm.text_model.model.config.use_cache = False
        audio_lm.text_model.model.gradient_checkpointing_disable()
        encoder=whisper_encoder(audio_lm)
        encoder.gradient_checkpointing=False
        encoder.dropout=encoder.layerdrop=0.
        for field in ('dropout','attention_dropout','activation_dropout','encoder_layerdrop'):
            setattr(encoder.config,field,0.)
        last=encoder.layers[3]
        last.dropout=last.activation_dropout=last.self_attn.dropout=0.
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.
        for layer in audio_lm.text_model.model.model.layers:
            layer.self_attn.attention_dropout = 0.
        self.train()
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        self.audio_lm.audio_encoder.eval()
        whisper_encoder(self.audio_lm).layers[3].train(mode)
        return self

    def audit(self):
        native = self.audio_lm
        if len(native.text_model.model.model.layers) != 32:
            raise ValueError("full native 32-layer LM required")
        counts = {"projector": 0, "lm": 0, "audio_last1": 0, "frozen": 0}
        core = native.text_model.model.model
        if set(core.routers) != set(ROUTER_INIT_BIAS) or len({id(r) for r in core.routers.values()}) != 6:
            raise ValueError("six independent MeSH routers required")
        if core.config.hidden_size == 960 and sum(p.numel() for p in core.routers.parameters()) != 28830:
            raise ValueError("production router parameter count differs")
        if core.config.hidden_size==960 and sum(p.numel() for p in core.repool.parameters())!=1465165:
            raise ValueError('production re-pooling/P2 parameter count differs')
        if {id(p) for p in native.projector.parameters()} & {id(p) for p in core.repool.projector2.parameters()}:
            raise ValueError('P1/P2 must have independent Parameters')
        for name, param in self.named_parameters():
            expected = trainable_name(name)
            if param.requires_grad != expected or param.dtype != torch.float32:
                raise ValueError(f"trainability/FP32 mismatch: {name}")
            role = "audio_last1" if name.startswith(AUDIO_PREFIX) else "projector" if name.startswith("audio_lm.projector.") else "lm" if expected else "frozen"
            counts[role] += param.numel()
        encoder=whisper_encoder(native)
        for name,module in native.audio_encoder.named_modules():
            selected=name=='encoder.encoder.layers.3' or name.startswith('encoder.encoder.layers.3.')
            if module.training!=(self.training and selected):raise ValueError('Whisper partial mode differs: '+name)
        if native.sep_token.requires_grad or any(p.requires_grad for p in encoder.layer_norm.parameters()):
            raise ValueError('SEP and Whisper output norm must remain frozen')
        if encoder.dropout or encoder.layerdrop or encoder.gradient_checkpointing:raise ValueError('Whisper dropout/layerdrop/recompute forbidden')
        last=encoder.layers[3]
        if last.dropout or last.activation_dropout or last.self_attn.dropout:raise ValueError('Whisper functional dropout must be zero')
        count=sum(p.numel() for n,p in self.named_parameters() if n.startswith(AUDIO_PREFIX))
        if core.config.hidden_size==960 and count!=1774080:raise ValueError('production Whisper last-block inventory differs')
        counts['audio_last1']=count
        if native.text_model.model.config.use_cache or native.text_model.model.is_gradient_checkpointing:
            raise ValueError("training cache/recomputation policy changed")
        if native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight:
            raise ValueError("native embedding/head tie lost")
        if native.text_model.embedding_layer.weight.requires_grad:
            raise ValueError("native shared embedding/output head must stay frozen")
        return counts

    def forward(self, batch, is_real=True):
        # Block3 retains derivatives through frozen output norm and both
        # P1/native50 and raw RePool paths. Other audio parameters stay frozen.
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        assignment=batch['metadata_batch'][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]
        counts=torch.bincount(assignment,minlength=batch['post_audio_tokens_batch']['input_ids'].shape[0])
        lengths = batch["post_audio_tokens_batch"]["attention_mask"].sum(-1) + 1+51*counts
        if bool((lengths > self.context_limit).any()):
            raise ValueError("native context exceeded; truncation forbidden")
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("this route requires FP32 with autocast disabled")
        core = self.audio_lm.text_model.model.model
        core.record_real = bool(is_real)
        try:
            from .frontend import forward
            output = forward(self.audio_lm,batch)
        finally:
            core.record_real = True
        if output.logits.dtype != torch.float32 or output.loss.dtype != torch.float32:
            raise ValueError("native forward/loss must remain FP32")
        if not bool(torch.isfinite(output.loss)):
            raise ValueError("nonfinite native answer-only CE")
        return output.loss


def build(args,device):
    from .initialization import construct
    from .contract import identity
    before=identity(args.checkpoint)
    instance,audit=construct(args,device='cpu',dtype='float32')
    if identity(args.checkpoint)!=before or audit['source_identity']!=before:raise ValueError('published source changed')
    core=instance.model.text_model.model.model
    audit.update(initialization_kind='trained504_step214_model_only_newV2A12_WhisperLast1_fullE1_E2',source_identity=before,
        fresh_original_routers_initialized=False,source_step=214,optimizer_created=False,scheduler_loaded=False,rng_loaded=False,data_cursor_loaded=False)
    model=TrainingModel(instance.model).to(device)
    return model,instance,audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items()
                   if not trainable_name(n)})

def base_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n:tensor_fingerprint(v) for n,v in model.state_dict().items() if trainable_name(n) and not extra_name(n)})


def gradient_audit(model,detailed=False):
    gradients=[];roles={}
    for name,p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:raise ValueError('frozen gradient: '+name)
            continue
        if p.grad is None or p.grad.dtype!=torch.float32 or not bool(torch.isfinite(p.grad).all()):raise ValueError('invalid gradient: '+name)
        gradients.append(p.grad)
        if detailed:
            role=parameter_role(name,p);roles[role]=roles.get(role,0.)+float(p.grad.norm())
    norm=torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):raise ValueError('nonfinite gradient norm')
    repool={}
    for role in ('repool_q','repool_k','repool_norm','repool_P2','gamma_logit','fusion_scale','window_gate_scale','window_gate_bias'):
        selected=[p.grad for n,p in model.named_parameters() if p.requires_grad and (
            (role=='repool_q' and '.repool.q.' in n) or (role=='repool_k' and '.repool.k.' in n) or
            (role=='repool_norm' and '.repool.query_norm.' in n) or
            (role=='repool_P2' and '.repool.projector2.' in n) or (role=='gamma_logit' and n.endswith('.repool.gamma_logit')) or
            (role in ('fusion_scale','window_gate_scale','window_gate_bias') and n.endswith('.repool.'+role)))]
        repool[role]=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(selected))))
    intervention={}
    for label,ending in (('lora_A','.lora_A'),('lora_B','.lora_B')):
        selected=[p.grad for n,p in model.named_parameters() if p.requires_grad and n.endswith(ending)]
        if selected:intervention[label]=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(selected))))
    audio=[p.grad for n,p in model.named_parameters() if p.requires_grad and n.startswith('audio_lm.audio_encoder.')]
    if audio:intervention['whisper_last1']=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(audio))))
    return dict(intervention_gradients=intervention,l2=float(norm),dtype='float32',roles=roles if detailed else None,repool_gradient_l2=repool,
        gamma_logit_gradient=float(model.audio_lm.text_model.model.model.repool.gamma_logit.grad))


def source_probe(model, batch):
    """Full-prompt conditioning with answer-free pooling and causal generation."""
    native, captured, trace = model.audio_lm, {}, []
    lm = native.text_model.model
    def capture(_module, _args, kwargs):
        captured.update({k: v.detach().clone() for k, v in kwargs.items() if torch.is_tensor(v)})
    handles = [lm.register_forward_pre_hook(capture, with_kwargs=True)]
    handles += [layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i))
                for i, layer in enumerate(lm.model.layers)]
    try:
        with torch.no_grad():
            loss = model(batch)
    finally:
        for handle in handles:
            handle.remove()
    if trace != list(TRACE):
        raise ValueError("MeSH l14_28 trajectory differs")
    labels, embeddings, mask = (captured[k] for k in ("labels", "inputs_embeds", "attention_mask"))
    for i in range(labels.shape[0]):
        length = int(mask[i].sum())
        response = batch["response_mask_batch"][i].bool()
        gold = batch["post_audio_tokens_batch"]["input_ids"][i][response]
        start = length - gold.numel()
        if (start < 52 or labels[i, :start].ne(-100).any() or labels[i, length:].ne(-100).any()
                or not torch.equal(labels[i, start:length], gold) or int(gold[-1]) != 0
                or not torch.equal(embeddings[i, 0], native.sep_token)
                or not torch.equal(embeddings[i, 51], native.sep_token)):
            raise ValueError("native sequence/response labels/SEP/EOS mismatch")
        segments=(captured['audio_assignment']==i).nonzero(as_tuple=True)[0]
        context={k:captured[k][segments] for k in ('audio_raw','audio_valid_frames','audio_average','audio_positions')}
        context['audio_assignment']=torch.zeros(segments.numel(),device=embeddings.device,dtype=torch.long)
        def options(n):return {**context,'query_regions':captured['query_regions'][i:i+1,:n]}
        prefix = embeddings[i:i+1, :start]
        with torch.no_grad():
            whole = lm(inputs_embeds=embeddings[i:i+1, :length], attention_mask=mask[i:i+1, :length], use_cache=False,**options(length)).logits
            first = lm(inputs_embeds=prefix, attention_mask=mask[i:i+1, :start], use_cache=False,**options(start)).logits[:, -1]
            torch.testing.assert_close(first, whole[:, start-1], rtol=1e-4, atol=1e-4)
            if not torch.equal(first.argmax(-1), whole[:, start-1].argmax(-1)):
                raise ValueError("training/inference first-token argmax mismatch")
            altered = embeddings[i:i+1, :length].clone()
            altered[:, start:] = 0
            future = lm(inputs_embeds=altered, attention_mask=mask[i:i+1, :length], use_cache=False,**options(length)).logits
            torch.testing.assert_close(future[:, :start], whole[:, :start], rtol=1e-4, atol=1e-4)
    return {"loss": float(loss), "sequence_tokens": int(labels.shape[1]), "layer_trace": trace,
            "native_labels_eos_sep": "PASS", "full_prompt_first_answer_and_no_target_feedback": "PASS"}


def parameter_role(name, param):
    if name.startswith(AUDIO_PREFIX):return 'audio_last1_no_decay' if param.ndim<2 or name.endswith('.bias') else 'audio_last1_decay'
    if '.repool.projector2.' in name:
        return 'repool_projector_no_decay' if param.ndim<2 or name.endswith('.bias') else 'repool_projector_decay'
    if '.repool.' in name:
        return 'repool_no_decay' if param.ndim<2 else 'repool_decay'
    if ".routers." in name:
        return "router"
    if name.startswith('audio_lm.projector.'):prefix='projector'
    else:
        match=re.search(r'\.model\.layers\.(\d+)\.',name)
        prefix='core' if match and 13<=int(match[1])<28 else 'other_lm'
    return prefix + ("_no_decay" if param.ndim < 2 or name.endswith(".bias") else "_decay")
