"""Offline asset/header inventory and active-path loading contract."""
import json
from pathlib import Path
import struct
from . import common

UNUSED = {'audio_embed.weight', 'audio_head.weight', 'lm_head.weight',
          *[f'audio_ffn_adaptor.{i}.{p}' for i in (0, 1, 3, 4) for p in ('weight', 'bias')],
          *[f'audio_out_projection.{i}.{p}' for i in (0, 1, 3) for p in ('weight', 'bias')]}
SMALL = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
         'special_tokens_map.json', 'chat_template.json', 'preprocessor_config.json',
         'mel_filters.npz', 'model.safetensors.index.json',
         'configuration_eureka_audio.py', 'modeling_eureka_audio.py')

def read_index(directory):
    directory = Path(directory).resolve()
    index = json.loads((directory/'model.safetensors.index.json').read_text(encoding='utf-8'))
    mapping, tensors, shards = index['weight_map'], {}, {}
    for name in sorted(set(mapping.values())):
        if Path(name).name != name:
            raise ValueError('shard names must be simple filenames')
        path = (directory/name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError('shard escapes model directory')
        with path.open('rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            if not 0 < n <= 64*1024**2:
                raise ValueError('invalid safetensors header length')
            header = json.loads(f.read(n))
        size = path.stat().st_size - n - 8
        spans = []
        for key, value in header.items():
            if key == '__metadata__':
                continue
            if key in tensors or mapping.get(key) != name:
                raise ValueError(f'duplicate/unindexed tensor: {key}')
            start, end = value['data_offsets']
            import math
            if (value['dtype'] != 'BF16' or end-start != 2*math.prod(value['shape'])
                    or not 0 <= start <= end <= size):
                raise ValueError(f'invalid BF16 payload inventory: {key}')
            spans.append((start, end)); tensors[key] = value
        spans.sort()
        if not spans or spans[0][0] != 0 or spans[-1][1] != size or any(
                a[1] != b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError('shard offsets overlap, have gaps or omit data')
        shards[name] = dict(bytes=path.stat().st_size, tensors=len(spans))
    if set(tensors) != set(mapping):
        raise ValueError('index and actual shard tensors differ')
    if index.get('metadata', {}).get('total_size') != sum(
            t['data_offsets'][1]-t['data_offsets'][0] for t in tensors.values()):
        raise ValueError('index total_size differs')
    return mapping, tensors, shards

def validate_inventory(expected, tensors):
    missing = set(expected)-set(tensors)
    extras = set(tensors)-set(expected)
    shapes = [k for k in expected if k in tensors and list(expected[k].shape) != tensors[k]['shape']]
    if missing or shapes or not extras <= UNUSED:
        raise ValueError(f'active model coverage failed: missing={sorted(missing)}, shapes={shapes}, '
                         f'unexplained={sorted(extras-UNUSED)}')
    return dict(required_keys=len(expected), allowed_unused_keys=sorted(extras), missing_keys=[])

def processor_check(directory):
    from transformers import Qwen3OmniMoeProcessor
    processor = Qwen3OmniMoeProcessor.from_pretrained(str(directory), local_files_only=True)
    validate_tokenizer(processor.tokenizer)
    return processor

def validate_tokenizer(tok):
    if (len(tok) != common.TOKENIZER_SIZE or len(tok.get_vocab()) != common.TOKENIZER_SIZE
            or tok.eos_token_id != common.EOS or tok.pad_token_id != common.PAD
            or any(tok.convert_tokens_to_ids(k) != v for k, v in common.TOKENS.items())):
        raise ValueError('Eureka tokenizer identity mismatch')

def check(directory, payload_hashes=False):
    common.offline()
    directory = Path(directory)
    files = {n: common.file_sha(directory/n) for n in SMALL}
    sources = json.loads((common.PACKAGE/'upstream/sources.json').read_text())
    reference = json.loads((common.PACKAGE/'upstream/assets.json').read_text())['files']
    for name in SMALL:
        if name.endswith('.py'):
            continue  # The following check permits newline-only source conversions.
        if files[name] != reference[name]:
            raise ValueError(f'published model/tokenizer/mel/index identity differs: {name}')
    for name, source in sources['files'].items():
        import hashlib
        digest = hashlib.sha256((common.PACKAGE/'upstream'/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if digest != source['sha256']:
            raise ValueError(f'vendored upstream source changed: {name}')
    for name in ('configuration_eureka_audio.py', 'modeling_eureka_audio.py'):
        # Normalize source newlines only; production tensor/config assets remain byte-hashed.
        import hashlib
        digest = hashlib.sha256((directory/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if digest != sources['files'][name]['sha256']:
            raise ValueError(f'original model source differs from pinned HF revision: {name}')
    config = json.loads((directory/'config.json').read_text())
    llm, enc = config['llm_config'], config['audio_encoder_config']
    if (config.get('model_type') != 'eureka_audio' or llm.get('num_hidden_layers') != 28
            or llm.get('hidden_size') != 2048 or llm.get('vocab_size') != common.VOCAB
            or enc.get('encoder_layers') != 32 or enc.get('d_model') != 1280
            or enc.get('num_mel_bins') != 128):
        raise ValueError('not the planned Eureka-Audio-Instruct architecture')
    mapping, tensors, shards = read_index(directory)
    import numpy as np
    with np.load(directory/'mel_filters.npz', allow_pickle=False) as filters:
        mel = filters['mel_128']
        if mel.shape != (128, 201) or not np.isfinite(mel).all():
            raise ValueError('invalid native mel filters')
    from .model import EurekaAudioConfig, EurekaSDPA, attention_audit
    import torch
    cfg = EurekaAudioConfig.from_pretrained(str(directory), local_files_only=True)
    with torch.device('meta'):
        instance = EurekaSDPA(cfg)
    coverage = validate_inventory(instance.state_dict(), tensors)
    backends = attention_audit(instance)
    del instance
    processor_check(directory)
    if payload_hashes:
        for name in shards:
            shards[name]['sha256'] = common.file_sha(directory/name)
    return dict(status='ASSETS_READY', small_files=files, shards=shards, coverage=coverage,
                attention=backends, tensor_count=len(tensors), hf_revision=sources['hf_revision'])

def compare_heads(directory, model):
    """Bounded CPU slices; reject conflicting active aliases before/after HF tying."""
    import torch
    from safetensors import safe_open
    directory = Path(directory)
    mapping, _, _ = read_index(directory)
    a, b = 'backbone.model.embed_tokens.weight', 'backbone.lm_head.weight'
    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    with safe_open(directory/mapping[a], framework='pt', device='cpu') as fa, \
         safe_open(directory/mapping[b], framework='pt', device='cpu') as fb:
        sa, sb = fa.get_slice(a), fb.get_slice(b)
        same = True
        for start in range(0, sa.get_shape()[0], 1024):
            va, vb = sa[start:start+1024], sb[start:start+1024]
            same = same and torch.equal(va, vb)
            if not torch.equal(model.get_input_embeddings().weight[start:start+1024].detach().cpu(), va):
                raise ValueError('loaded input embedding differs from checkpoint')
            if not torch.equal(model.get_output_embeddings().weight[start:start+1024].detach().cpu(), vb):
                raise ValueError('loaded active head differs from checkpoint')
        if tied and not same:
            raise ValueError('conflicting checkpoint tensors for tied embedding/head')
    return dict(active_tied=tied, active_source_values_equal=same,
                unused_top_level_head='lm_head.weight: not used by published understanding forward')
