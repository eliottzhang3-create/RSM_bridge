"""Explicit four-head CA interventions; none modifies the native50 audio path."""
import torch
from samsone356m_internal_common.engine import summary


def coarse(features, mask, counts):
    if features.shape[1] % 150 or mask.shape != counts.shape or not torch.equal(mask, counts > 0):
        raise ValueError('per-segment150 features/valid-frame counts required')
    # Every group of3 stays inside a150-position segment. A partial last
    # Whisper bin is weighted by its true frame count, not treated as full10.
    groups = features.reshape(features.shape[0], -1, 3, features.shape[-1])
    weights = counts.reshape(counts.shape[0], -1, 3).to(features.dtype)
    means = (groups*weights[:, :, :, None]).sum(2)/weights.sum(-1).clamp_min(1)[:, :, None]
    result = means[:, :, None].expand_as(groups).reshape_as(features)
    return result*mask[:, :, None]


def retrieve(module, core1, features, audio_mask, query_mask, option_ids, mode='Normal', counts=None, keep_attention=False):
    if core1.shape[0] != 1 or core1.dtype != torch.float32 or features.dtype != torch.float32:
        raise ValueError('CA analysis requires batch1 FP32')
    if audio_mask.dtype != torch.bool or not bool(audio_mask.any()) or option_ids.shape != query_mask.shape:
        raise ValueError('aligned nonempty acoustic mask and query ownership required')
    if mode == 'CA-Coarse':
        features = coarse(features, audio_mask, counts)
    positions = query_mask[0].nonzero().flatten()
    delta = torch.zeros_like(core1)
    if not len(positions):
        return delta, dict(query_count=0, active_candidates=0, valid_audio_positions=int(audio_mask.sum()), mode=mode), {}
    f = features[0, audio_mask[0]]
    q = module.q(module.query_norm(core1[0, positions])).reshape(-1, 4, 32).transpose(0, 1)
    k = module.k(f).reshape(-1, 4, 32).transpose(0, 1)
    v = module.v(f).reshape(-1, 4, 32).transpose(0, 1)
    weights = torch.softmax((q@k.transpose(-1, -2))*(32**-.5), -1)
    if mode == 'CA-Uniform':
        weights = torch.full_like(weights, 1/f.shape[0])
    retrieved = (weights@v).transpose(0, 1).reshape(-1, 128)
    residual = module.o(retrieved)
    owners = option_ids[0, positions]
    active = sorted(set(owners.cpu().tolist()))
    if any(i < 0 for i in active):
        raise ValueError('query outside structured option ownership')
    candidate_weights = torch.stack([weights[:, owners == i].mean(1) for i in active], 1)
    candidate_residuals = torch.stack([residual[owners == i].mean(0) for i in active])
    if mode == 'CA-Shared':
        shared = candidate_residuals.mean(0)
        residual = shared[None].expand_as(residual)
        weights = candidate_weights.mean(1)[:, None].expand_as(weights)
        candidate_weights = weights[:, :1].expand(-1, len(active), -1)
        candidate_residuals = shared[None].expand(len(active), -1)
    delta[0, positions] = residual
    entropy = -(weights.double()*weights.double().clamp_min(1e-300).log()).sum(-1)
    vectors = candidate_residuals.double()
    norm = vectors.norm(dim=-1)
    cosden = norm[:, None]*norm[None, :]
    cos = vectors@vectors.T/cosden.clamp_min(1e-300)
    valid_cos = cosden > 1e-30
    distance = (vectors[:, None]-vectors[None]).norm(dim=-1)
    #30 temporal bins per segment, using actual valid positions; full150 is
    # retained only for the predefined, gold-blind case rows.
    fullweights = weights.new_zeros(4, len(positions), features.shape[1])
    fullweights[:, :, audio_mask[0]] = weights
    temporal = fullweights.reshape(4, len(positions), -1, 5).sum(-1)
    bycandidate = {str(i): dict(query_count=int((owners == i).sum()),
        temporal_attention=temporal[:, owners == i].mean(1).cpu().tolist(),
        residual_norm=summary(residual[owners == i].double().norm(dim=-1))) for i in active}
    audit = dict(mode=mode, query_count=len(positions), query_positions=positions.cpu().tolist(), active_candidates=len(active),
        candidate_ids=active, valid_audio_positions=f.shape[0], heads=4,
        head_entropy=[summary(entropy[h]) for h in range(4)],
        head_KL_to_uniform=[summary(torch.log(entropy.new_tensor(float(f.shape[0])))-entropy[h]) for h in range(4)],
        head_max_weight=[summary(weights[h].max(-1).values) for h in range(4)],
        head_effective_positions=[summary(entropy[h].exp()) for h in range(4)],
        candidate_output_cosine=cos.cpu().tolist(), candidate_cosine_defined=valid_cos.cpu().tolist(),
        candidate_output_distance=distance.cpu().tolist(), by_candidate=bycandidate,
        shared_is_nonlocal_intervention=mode == 'CA-Shared')
    arrays = dict(attention=fullweights.cpu().numpy(), query_positions=positions.cpu().numpy(), query_owners=owners.cpu().numpy()) if keep_attention else {}
    return delta, audit, arrays
