"""One audio encode/project, one joint four-exit forward, one total-loss backward."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from .contract import MAX_TOKENS, PROCESS_SUPERVISION_WEIGHT, CORE_START, CORE_END, PHYSICAL_LAYERS
from .recurrent import RecurrentDecoder, install

EMBEDDING_ALIASES = {'audio_lm.text_model.' + name for name in
                    ('model.model.embed_tokens.weight', 'model.lm_head.weight', 'embedding_layer.weight')}


def trainable_name(name):
    return name.startswith(('audio_lm.projector.', 'audio_lm.text_model.')) and name not in EMBEDDING_ALIASES


def parameter_group(name):
    if not trainable_name(name):
        return 'frozen'
    if any(key in name for key in ('.shared_gate.', '.loop_loras.', '.step_loras.')):
        return 'gate'
    if '.model.layers.' in name and int(name.split('.model.layers.')[1].split('.')[0]) in range(CORE_START, CORE_END):
        return 'loop'
    return 'other'


class TrainingModel(nn.Module):
    def __init__(self, audio_lm):
        super().__init__()
        self.audio_lm = audio_lm.float()
        audio_lm.requires_grad_(False)
        audio_lm.projector.requires_grad_(True)
        audio_lm.text_model.requires_grad_(True)
        audio_lm.text_model.embedding_layer.weight.requires_grad_(False)
        audio_lm.text_model.model.config.use_cache = False
        audio_lm.text_model.model.gradient_checkpointing_disable()
        install(audio_lm.text_model.model)
        self.last_loss_components = {}
        self.train()
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        self.audio_lm.audio_encoder.eval()
        return self

    def audit(self):
        native, counts = self.audio_lm, dict(loop=0, gate=0, other=0, frozen=0)
        decoder = native.text_model.model.model
        if not isinstance(decoder, RecurrentDecoder) or len({id(x) for x in decoder.layers}) != PHYSICAL_LAYERS:
            raise ValueError('32 physical layers are required')
        for name, p in self.named_parameters():
            if p.requires_grad != trainable_name(name) or p.dtype != torch.float32:
                raise ValueError('trainability/FP32 mismatch: ' + name)
            counts[parameter_group(name)] += p.numel()
        if (native.sep_token.requires_grad or any(m.training for m in native.audio_encoder.modules()) or
                native.text_model.embedding_layer.weight.requires_grad or
                native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight):
            raise ValueError('frozen native encoder/SEP/tied head contract changed')
        if decoder.config.use_cache or decoder.gradient_checkpointing:
            raise ValueError('cache/recomputation must remain disabled')
        if (len(decoder.loop_loras) != 4 or len(decoder.step_loras) != PHYSICAL_LAYERS - CORE_END
                or any(len(bank) != CORE_END-CORE_START for bank in decoder.loop_loras)
                or any(layer.self_attn.layer_idx != i for i, layer in enumerate(decoder.layers))):
            raise ValueError('LoRA inventory changed')
        return counts

    def losses(self, batch, details=False):
        if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
            raise ValueError('FP32 without autocast required')
        native = self.audio_lm
        audio, mask = native.audio_encoder(batch['audio_features_batch'])
        projected, audio_mask = native.projector(audio, mask)
        batch_size = batch['views'][0]['post_audio_tokens_batch']['input_ids'].shape[0]
        empty = native.text_model.get_embeddings_from_tokens(batch['pre_audio_tokens_batch']['input_ids'])
        streams = []
        for view in batch['views']:
            tokens = view['post_audio_tokens_batch']
            if bool((tokens['attention_mask'].sum(-1) + 52 > MAX_TOKENS).any()):
                raise ValueError('native 500-token bound exceeded; no truncation')
            embeds = native.text_model.get_embeddings_from_tokens(tokens['input_ids'])
            streams.append(native._combine_embeds_for_lm_input(projected, audio_mask, batch['metadata_batch'],
                empty, batch['pre_audio_tokens_batch']['attention_mask'], tokens, embeds,
                tokens['attention_mask'], view['response_mask_batch'], max_tokens=None))
        if len(streams) != 4:
            raise ValueError('three step streams and one answer stream required')
        width = max(item[0].shape[1] for item in streams)
        embeddings = torch.cat([F.pad(x, (0, 0, 0, width - x.shape[1])) for x, _, _ in streams])
        masks = torch.cat([F.pad(m, (0, width - m.shape[1])) for _, m, _ in streams])
        outputs = native.text_model.model.model.forward_joint(embeddings, masks, batch_size)
        losses = []
        for hidden, (_, _, labels) in zip(outputs, streams):
            labels = F.pad(labels, (0, width - labels.shape[1]), value=-100)
            target = labels[:, 1:]
            selected = target != -100
            if not selected.any():
                raise ValueError('branch has no supervised tokens')
            logits = native.text_model.model.lm_head(hidden[:, :-1][selected])
            losses.append(F.cross_entropy(logits, target[selected]))
        lc = torch.stack(losses[:3]).mean()
        total = losses[3] + PROCESS_SUPERVISION_WEIGHT * lc
        if total.dtype != torch.float32 or not bool(torch.isfinite(total)):
            raise ValueError('nonfinite/non-FP32 joint loss')
        values = dict(La=losses[3], Lc1=losses[0], Lc2=losses[1], Lc3=losses[2], Lc=lc, total=total)
        self.last_loss_components = {key: float(value.detach()) for key, value in values.items()}
        return (values, streams, outputs) if details else values

    def forward(self, batch):
        return self.losses(batch)['total']


def build(args, device):
    from .initialization import construct
    instance, audit = construct(args, device='cpu', dtype='float32')
    model = TrainingModel(instance.model).to(device)
    decoder = model.audio_lm.text_model.model.model
    audit.update(recurrence='L14-25 x4; per-pass LoRA8/16; shared gate; three step exits',
                 answer_logical_layers=68, loop_lora_parameters=sum(p.numel() for p in decoder.loop_loras.parameters()),
                 step_lora_parameters=sum(p.numel() for p in decoder.step_loras.parameters()), trainability=model.audit())
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items() if not trainable_name(n)})


def gradient_audit(model, detailed=False):
    roles = {name: 0. for name in ('projector', 'gate', 'loop_lora', 'step_lora', 'tail_base', 'final_norm')}
    gradients = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise ValueError('frozen gradient: ' + name)
            continue
        if p.grad is None or p.grad.dtype != torch.float32 or not bool(torch.isfinite(p.grad).all()):
            raise ValueError('missing/nonfinite/non-FP32 gradient: ' + name)
        gradients.append(p.grad)
        key = ('projector' if name.startswith('audio_lm.projector.') else
               'loop_lora' if '.loop_loras.' in name else 'step_lora' if '.step_loras.' in name else
               'gate' if '.shared_gate.' in name else 'final_norm' if '.model.norm.' in name else
               'tail_base' if '.model.layers.' in name and int(name.split('.model.layers.')[1].split('.')[0]) >= 25 else None)
        if key and detailed:
            roles[key] += float(torch.linalg.vector_norm(p.grad))
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if detailed and any(value <= 0 for value in roles.values()):
        raise ValueError('missing task gradient role: ' + str(roles))
    return dict(l2=float(norm), dtype='float32', roles=roles if detailed else None)


def source_probe(model, batch):
    with torch.no_grad():
        values, streams, outputs = model.losses(batch, details=True)
        native = model.audio_lm
        for phase, (_, mask, labels) in enumerate(streams):
            for i in range(labels.shape[0]):
                positions = torch.where(labels[i] != -100)[0]
                target = labels[i, positions]
                if phase < 3 and (target.numel() > 60 or (target == 0).any()):
                    raise ValueError('step EOS/body bound violated')
                if phase == 3 and (target[-1] != 0 or (target == 0).sum() != 1):
                    raise ValueError('answer EOS contract violated')
                if not torch.equal(streams[phase][0][i, 0], native.sep_token) or not torch.equal(streams[phase][0][i, 51], native.sep_token):
                    raise ValueError('native audio SEP layout changed')
        embeds, mask, labels = streams[3]
        for i in range(labels.shape[0]):
            start = int(torch.where(labels[i] != -100)[0][0])
            for end in (start, min(start + 1, int(mask[i].sum()))):
                hidden = native.text_model.model.model(inputs_embeds=embeds[i:i+1, :end], attention_mask=mask[i:i+1, :end], use_cache=False).last_hidden_state
                got = native.text_model.model.lm_head(hidden[:, -1])
                expected = native.text_model.model.lm_head(outputs[3][i:i+1, end - 1])
                torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
    return dict(losses={key: float(value) for key, value in values.items()}, joint_views=4,
                step_eos=False, answer_eos=True, native_labels_sep='PASS', prefix_logits='PASS')
