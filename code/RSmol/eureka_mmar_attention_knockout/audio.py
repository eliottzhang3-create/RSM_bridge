"""Native numeric audio frontend without source, waveform or mel hashes."""
from eureka_audio.inputs import NativeInputs


def process(path, mel_filter):
    import numpy as np
    from eureka_audio.audio import load_audio
    from eureka_audio.upstream import official_audio as native
    wav,sr=load_audio(path)
    detail=dict(source_rate=sr,source_channels=wav.shape[0],source_samples=wav.shape[1])
    wav=native.convert_audio(wav,sr,native.SAMPLE_RATE,1)
    arr=native.pad_dim_to_multiple_of_1280(wav.numpy()).squeeze(0)
    if not np.isfinite(arr).all() or not len(arr): raise ValueError('invalid native waveform')
    mel=native.audio_to_mel(arr,str(mel_filter))
    if mel.shape!=(128,len(arr)//160) or not np.isfinite(mel).all(): raise ValueError('invalid native mel')
    detail.update(resampled_samples=wav.shape[-1],padded_samples=len(arr),audio_tokens=len(arr)//1280)
    return mel,len(arr)//1280,detail


class Inputs(NativeInputs):
    def _process_audio_info(self,messages):
        values=[item for msg in messages for item in msg['content'] if item['type']=='audio_url']
        if len(values)!=1: raise ValueError('one audio per question required')
        mel,frames,self.audio_info=process(values[0]['audio_url']['url'],self.mel_filter_path)
        return [mel],[frames],frames
