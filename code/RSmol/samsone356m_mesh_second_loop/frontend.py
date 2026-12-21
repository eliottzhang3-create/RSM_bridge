"""CPU native waveform/Whisper frontend; silence preserves the real padding mask."""
import math
import torch
from samsone_stage1 import audio
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_mesh_mmar_analysis.frontend import tensor_sha
from . import config

def inspect_audio(path):
    import soundfile as sf
    before=path.stat()
    info=sf.info(str(path))
    if info.frames<=0 or info.samplerate<=0 or info.channels<=0: raise ValueError('empty/invalid audio')
    result=dict(encoded_sha256=config.file_sha(path),encoded_bytes=before.st_size,
        source_frames=info.frames,source_rate=info.samplerate,source_channels=info.channels,
        valid_samples=min((info.frames*16000+info.samplerate-1)//info.samplerate,480000))
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise ValueError('audio changed during inspection')
    return result

class Frontend:
    def __init__(self,instance):
        self.instance=instance
        # Uniform CPU frontend matches the original CPU cache provenance. LM remains on GPU.
        instance.model.audio_encoder.to('cpu').eval()
        instance.model.projector.to('cpu').eval()
        self.silence_cache={}

    def encode(self,waveform,mask):
        instance=self.instance
        if waveform.dtype!=torch.float32 or waveform.device.type!='cpu' or mask.shape!=waveform.shape:
            raise ValueError('native CPU FP32 processed waveform/mask required')
        with torch.inference_mode(),torch.autocast(device_type='cpu',enabled=False):
            features=instance.feature_extractor(waveform,mask)
            fingerprints={k:tensor_fingerprint(v) for k,v in features.items()}
            value,amask=instance.model.audio_encoder(features)
            projected,amask=instance.model.projector(value,amask)
        if projected.shape!=(1,50,instance.model.text_model.model.config.hidden_size) or not bool(torch.isfinite(projected).all()) or not bool((amask==1).all()):
            raise ValueError('native finite audio50/projector/all-valid mask required')
        return projected.detach(),fingerprints

    def correct(self,path,metadata):
        wave=audio.load_audio(path,sample_rate=16000)
        wave,mask=self.instance.to_mono(wave,torch.ones_like(wave))
        wave,mask=self.instance.crop_or_pad(wave,mask)
        if int(mask.sum())!=metadata['valid_samples']: raise ValueError('header-derived native resample length differs')
        projected,features=self.encode(wave,mask)
        if config.file_sha(path)!=metadata['encoded_sha256']: raise ValueError('audio changed during encoding')
        return projected,dict(features=features,processed_waveform=tensor_fingerprint(wave),
            processed_mask=tensor_fingerprint(mask),frontend_device='cpu',prefix_reused=False)

    def silence(self,valid_samples,expected_feature_mask=None):
        if not 0<valid_samples<=480000: raise ValueError('invalid native valid sample count')
        waveform=torch.zeros(1,480000,dtype=torch.float32)
        mask=torch.zeros_like(waveform);mask[:,:valid_samples]=1
        with torch.inference_mode(): features=self.instance.feature_extractor(waveform,mask)
        masks={k:tensor_fingerprint(v) for k,v in features.items() if 'mask' in k}
        if expected_feature_mask is not None and masks!=expected_feature_mask:
            raise ValueError('silence must preserve original feature attention mask exactly')
        key=config.sha(masks)
        reused=key in self.silence_cache
        if not reused:
            with torch.inference_mode(),torch.autocast(device_type='cpu',enabled=False):
                value,amask=self.instance.model.audio_encoder(features)
                value,amask=self.instance.model.projector(value,amask)
            if value.shape[1]!=50 or not bool((amask==1).all()) or not bool(torch.isfinite(value).all()):
                raise ValueError('silence native audio50 differs')
            self.silence_cache[key]=value.detach()
        return self.silence_cache[key],dict(policy='processed_waveform_zero_with_original_mask',
            valid_samples=valid_samples,processed_waveform=tensor_fingerprint(waveform),
            processed_mask=tensor_fingerprint(mask),features={k:tensor_fingerprint(v) for k,v in features.items()},
            projected_sha256=tensor_sha(self.silence_cache[key]),encoder_cache_reused=reused,frontend_device='cpu')

    def prefix(self,projected,description):
        lm=self.instance.model.text_model.model
        device=next(lm.parameters()).device
        with torch.inference_mode():
            ids=torch.tensor([description['token_ids']],device=device)
            text=lm.get_input_embeddings()(ids)
            sep=self.instance.model.sep_token.to(device)[None,None]
            prefix=torch.cat([sep,projected.to(device),sep,text],1)
        mask=torch.ones(prefix.shape[:2],device=device,dtype=torch.long)
        if prefix.shape[1]!=len(description['regions']) or prefix.dtype!=torch.float32:
            raise ValueError('native SEP/audio50/SEP/text assembly differs')
        return prefix,mask
