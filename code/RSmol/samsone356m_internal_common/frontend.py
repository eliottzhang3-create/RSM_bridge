"""One CPU native audio forward, persistent identity-bound pooled50/CA150 caches."""
import json
import platform
import torch
from samsone_stage1 import audio, common
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_mesh_mmar_analysis.frontend import model_digest, tensor_sha
from samsone356m_mesh_mmar_analysis.storage import save_arrays, load_arrays
from samsone356m_mesh_l1424_mechanisms.frontend import cache_lock
from samsone356m_mesh_second_loop.frontend import Frontend as NativePrefix


class Frontend(NativePrefix):
    def __init__(self, instance, root, source_sha, ca=False):
        super().__init__(instance)
        self.root, self.ca = root/'_frontend_cache', ca
        self.encoder_sha = model_digest(instance.model.audio_encoder)
        self.projector_sha = model_digest(instance.model.projector)
        self.environment = dict(torch=str(torch.__version__), python=platform.python_version(),
                                threads=torch.get_num_threads(), backend=audio.BACKEND,
                                source=source_sha, device='cpu', dtype='float32')

    def cached(self, kind, identity, producer):
        folder = self.root/kind/common.sha(identity)
        with cache_lock(folder):
            receipt_path = folder/'receipt.json'
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
                if receipt['identity'] != identity:
                    raise ValueError('frontend cache identity differs')
                arrays = load_arrays(folder, receipt['artifact'])
                tensors = {k: torch.from_numpy(v) for k, v in arrays.items()}
                if any(not bool(torch.isfinite(v).all()) for v in tensors.values()):
                    raise ValueError('nonfinite frontend cache')
                return tensors, receipt['metadata'], True
            tensors, metadata = producer()
            artifact = save_arrays(folder, 'values.npz', {k: v.detach().cpu().numpy() for k, v in tensors.items()})
            common.write_json(receipt_path, dict(identity=identity, artifact=artifact, metadata=metadata))
            return tensors, metadata, False

    def audio(self, path, meta, silence=False):
        identity = dict(version='native50_plus_masked150_v1', silence=silence, valid_samples=meta['valid_samples'],
                        encoded_sha256=None if silence else meta['encoded_sha256'], encoder=self.encoder_sha,
                        ca=self.ca, environment=self.environment)

        def encode():
            if silence:
                wave = torch.zeros(1, 480000, dtype=torch.float32)
                mask = torch.zeros_like(wave)
                mask[:, :meta['valid_samples']] = 1
            else:
                wave = audio.load_audio(path, sample_rate=16000)
                wave, mask = self.instance.to_mono(wave, torch.ones_like(wave))
                wave, mask = self.instance.crop_or_pad(wave, mask)
            if int(mask.sum()) != meta['valid_samples']:
                raise ValueError('native effective audio length differs from header audit')
            captured = []
            handle = None
            if self.ca:
                handle = self.instance.model.audio_encoder.encoder.register_forward_hook(lambda _m, _v, out: captured.append(out[0].detach()))
            try:
                with torch.inference_mode(), torch.autocast(device_type='cpu', enabled=False):
                    features = self.instance.feature_extractor(wave, mask)
                    pooled, amask = self.instance.model.audio_encoder(features)
            finally:
                if handle is not None:
                    handle.remove()
            if pooled.shape != (1, 50, 384) or pooled.dtype != torch.float32 or not bool((amask == 1).all()):
                raise ValueError('native all-valid50 audio shape differs')
            values = dict(pooled=pooled, native_mask=amask)
            if self.ca:
                from samsone356m_mesh_l14_28x2_acoustic_qnorm.acoustic import pool_acoustic
                if len(captured) != 1:
                    raise ValueError('CA and native50 must share exactly one Whisper call')
                raw = captured[0]
                valid_samples = torch.tensor([meta['valid_samples']], dtype=torch.long)
                high, valid = pool_acoustic(raw, valid_samples)
                frames = (meta['valid_samples']+319)//320
                counts = (torch.arange(1500)[None] < frames).reshape(1, 150, 10).sum(-1)
                values.update(high=high, ca_mask=valid, counts=counts)
                if high.shape != (1, 150, 384) or not torch.equal(counts > 0, valid):
                    raise ValueError('masked150/counts differ')
            if any(not bool(torch.isfinite(v).all()) for v in values.values()):
                raise ValueError('nonfinite native/CA audio encoding')
            if not silence and common.file_sha(path) != meta['encoded_sha256']:
                raise ValueError('audio changed during encoding')
            metadata = dict(processed_waveform=tensor_fingerprint(wave), processed_mask=tensor_fingerprint(mask),
                            features={k: tensor_fingerprint(v) for k, v in features.items()}, silence=silence,
                            valid_samples=meta['valid_samples'], frontend_device='cpu',
                            encoder_calls=1, native_audio_tokens=50, ca_positions=150 if self.ca else 0)
            return values, metadata

        values, audit, reused = self.cached('encoder', identity, encode)
        project_identity = dict(encoder_identity=common.sha(identity), projector=self.projector_sha, environment=self.environment)

        def project():
            with torch.inference_mode(), torch.autocast(device_type='cpu', enabled=False):
                projected, amask = self.instance.model.projector(values['pooled'], values['native_mask'])
            if projected.shape != (1, 50, self.instance.model.text_model.model.config.hidden_size) or not bool((amask == 1).all()):
                raise ValueError('projected native50 shape differs')
            return dict(projected=projected), dict(projected_sha256=tensor_sha(projected))

        projected, paudit, preused = self.cached('projector', project_identity, project)
        context = {k: values[k] for k in ('high', 'ca_mask', 'counts')} if self.ca else None
        audit = dict(audit, **paudit, encoder_cache_reused=reused, projector_cache_reused=preused,
                     encoder_sha256=self.encoder_sha, projector_sha256=self.projector_sha,
                     encoder_identity_sha256=common.sha(identity), projector_identity_sha256=common.sha(project_identity))
        if context:
            audit['ca_features_sha256'] = tensor_sha(context['high'])
            audit['ca_mask_sha256'] = tensor_sha(context['ca_mask'])
            audit['ca_valid_positions'] = int(context['ca_mask'].sum())
        return projected['projected'], context, audit
