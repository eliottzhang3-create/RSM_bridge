"""Capture the public native prefix once, without running a generation step."""
import os
import hashlib
from . import config


class PrefixReady(Exception):
    pass


def bind_gpu_environment():
    # Container visibility is authoritative. Host NVIDIA UUID/indices are not
    # CUDA ordinals. Torch's actual visibility is checked after import.
    if not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('GPU_DEVICE_ORDINAL'):
        os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_DEVICE_ORDINAL']
    return {k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL','NVIDIA_VISIBLE_DEVICES')}


def gpu():
    import torch
    env = {k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL','NVIDIA_VISIBLE_DEVICES')}
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('one actual visible CUDA device required: '+repr(dict(env,
            available=torch.cuda.is_available(), count=torch.cuda.device_count(), build=torch.version.cuda)))
    torch.cuda.set_device(0)
    return dict(env, device='cuda:0', name=torch.cuda.get_device_name(0), count=1, torch_cuda=torch.version.cuda)


def tensor_sha(value):
    x = value.detach().cpu().contiguous()
    return config.sha(dict(shape=list(x.shape),dtype=str(x.dtype),
        bytes_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest()))


def model_digest(model):
    # Include nonpersistent buffers too; none may silently change in inference.
    return config.sha({kind+':'+name:tensor_sha(value) for kind,items in
        (('parameter',model.named_parameters()),('buffer',model.named_buffers())) for name,value in items})


def capture(instance, path, description):
    import torch
    from samsone_stage1.runtime import tensor_fingerprint
    path = path.resolve()
    before = path.stat()
    if not path.is_file() or before.st_size <= 0:
        raise ValueError('missing/empty audio: '+str(path))
    encoded = config.file_sha(path)
    lm = instance.model.text_model.model
    saved, observed, handles = {}, dict(encoder_calls=0, projector_calls=0), []
    old = lm.__dict__.get('generate'); had = 'generate' in lm.__dict__
    def stop(**kwargs):
        expected = dict(max_new_tokens=100,do_sample=False,num_beams=1,early_stopping=False,no_repeat_ngram_size=0)
        if any(kwargs.get(k) != v for k,v in expected.items()):
            raise ValueError('native generation configuration changed at prefix capture')
        saved.update(inputs_embeds=kwargs['inputs_embeds'],attention_mask=kwargs['attention_mask'])
        raise PrefixReady()
    def waveform(_m,_v,out):
        observed['processed_waveform'] = tensor_fingerprint(out[0])
    def features(_m,_v,out):
        observed['features'] = {k:tensor_fingerprint(v) for k,v in out.items()}
    def encoder(_m,_v,out):
        observed['encoder_calls'] += 1
        if out[0].shape[1:] != (50,384) or not bool(torch.isfinite(out[0]).all()):
            raise ValueError('native audio encoder must return finite50x384')
    def projector(*_):
        observed['projector_calls'] += 1
    lm.generate = stop
    try:
        handles = [instance.crop_or_pad.register_forward_hook(waveform),
            instance.feature_extractor.register_forward_hook(features),
            instance.model.audio_encoder.register_forward_hook(encoder),
            instance.model.projector.register_forward_hook(projector)]
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):
            try:
                instance(audio=[path],prompt=description['prompt'] if 'prompt' in description else description['_prompt'])
            except PrefixReady:
                pass
    finally:
        if had:
            lm.generate = old
        else:
            del lm.generate
        for handle in handles:
            handle.remove()
    if not saved or observed['encoder_calls'] != 1 or observed['projector_calls'] != 1:
        raise ValueError('exactly one native prefix/encoder/projector call required')
    prefix,mask = saved['inputs_embeds'],saved['attention_mask']
    if (prefix.shape != (1,len(description['regions']),lm.config.hidden_size) or prefix.dtype != torch.float32
        or not bool(torch.isfinite(prefix).all()) or mask.shape != prefix.shape[:2] or not bool((mask == 1).all())):
        raise ValueError('native full-sequence prefix differs')
    tokens = torch.tensor([description['token_ids']],device=prefix.device)
    with torch.inference_mode():
        embedded = lm.get_input_embeddings()(tokens)
    if (not torch.equal(prefix[:,52:],embedded) or not torch.equal(prefix[0,0],instance.model.sep_token)
        or not torch.equal(prefix[0,51],instance.model.sep_token)):
        raise ValueError('native twoSEP/audio50/text embedding order differs')
    after = path.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise ValueError('audio changed during native capture')
    observed.update(encoded_sha256=encoded,encoded_bytes=before.st_size,
        prefix_sha256=tensor_sha(prefix),prefix_shape=list(prefix.shape),mask_sha256=tensor_sha(mask),
        audio_encoded_once=True)
    return prefix,mask,observed
