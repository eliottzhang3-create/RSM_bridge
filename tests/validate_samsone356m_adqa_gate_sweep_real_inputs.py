"""All3000 actual ADQA metadata + native/letter tokens; no weights/audio decoding."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
import time
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--adqa-dir',type=Path,default=Path('C:/Xlance/assets/ADQA'))
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(v.resolve()) for v in a.dependency_dir]+[str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda n,*x,**kw:None if n=='torchaudio.lib._torchaudio' else find(n,*x,**kw)):
        import torchaudio
    import torch
    from transformers import AutoTokenizer,AutoConfig
    from samsone_stage1 import common
    common.offline();common.vendor();torch.set_num_threads(1)
    from samsone.inference.models import Samsone356M
    from samsone356m_loop_adqa_mmar_analysis import data
    from samsone356m_adqa_gate_sweep import arguments, config
    assets=common.ROOT/'samsone356m_eval/assets/smollm2-360m'
    tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True);tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    mapping={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    obj=Samsone356M.__new__(Samsone356M);obj.device=torch.device('cpu')
    obj._original_to_pruned_token_id={v:k for k,v in mapping.items()}
    obj.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=AutoConfig.from_pretrained(assets,local_files_only=True))))
    args=arguments.resolve(arguments.parser().parse_args(['--dataset-dir',str(a.adqa_dir)]))
    started=time.monotonic();source=config.source_identity();original=common.file_sha
    def no_audio_hash(path):
        if Path(path).suffix.lower() in ('.wav','.flac','.mp3'):raise AssertionError('audio hashing forbidden')
        return original(path)
    with patch.object(common,'file_sha',side_effect=no_audio_hash):catalog,audit=data.prepare(args)
    descriptions,text=data.audit_prompts(obj,catalog)
    assert len(catalog)==3000 and all(r['gold_slots'] for r in catalog)
    for row,d in zip(catalog,descriptions):
        assert set(d)==set(config.PROTOCOLS)
        assert len(d['native']['candidate_ids'])==len(row['choices'])
        assert d['native']['candidate_ids']==d['letter']['candidate_ids']
        assert 'audio_source_sha256' not in row
    expected='ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3'
    assert audit['assets']['metadata_sha256']==expected
    assert source==config.source_identity()
    result=dict(status='PASS_REAL_ADQA3000_METADATA_AND_PROMPTS',seconds=time.monotonic()-started,
        rows=3000,metadata_sha256=expected,input_audit=audit,prompts=text,
        slot_counts=dict(Counter(len(r['choices']) for r in catalog)),
        multiple_gold_ids=[r['id'] for r in catalog if len(r['gold_slots'])>1],
        empty_slot_ids=[r['id'] for r in catalog if len(r['choices'])!=len(r['nonempty_slots'])],
        conditions=dict(zip(config.CONDITIONS,config.FORMULAS)),source_sha256=source,
        weights_loaded=False,audio_decoded=False,audio_hashed=False,cuda='NOT_RUN',remote_submission='NOT_RUN')
    path=ROOT/'audit_reports/samsone356m_adqa_gate_sweep_real_inputs.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
