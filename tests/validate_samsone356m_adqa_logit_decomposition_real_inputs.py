"""Real ADQA3000 native-only metadata/token admission; no historical logits, audio decoding or model weights."""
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
    p.add_argument('--dataset-dir',type=Path,default=Path('C:/Xlance/assets/ADQA'))
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    sys.path[:0]=[str(v.resolve()) for v in a.dependency_dir]+[str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);sys.modules['code']=mod
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda n,*x,**kw:None if n=='torchaudio.lib._torchaudio' else find(n,*x,**kw)):
        import torchaudio
    import torch,numpy as np
    from transformers import AutoTokenizer,AutoConfig
    from samsone_stage1 import common
    common.offline();common.vendor();torch.set_num_threads(1)
    from samsone.inference.models import Samsone356M
    from samsone356m_adqa_logit_decomposition import arguments,inputs,metrics
    started=time.monotonic();before=arguments.source_identity()
    assets=common.ROOT/'samsone356m_eval/assets/smollm2-360m'
    obj=Samsone356M.__new__(Samsone356M);obj.device=torch.device('cpu')
    tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True);tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    mapping=json.loads((common.PACKAGE/'prune_map.json').read_text());obj._original_to_pruned_token_id={int(v):int(k) for k,v in mapping.items()}
    obj.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=AutoConfig.from_pretrained(assets,local_files_only=True))))
    args=arguments.parse(['adqa','--dataset-dir',str(a.dataset_dir),'--output-dir',str(ROOT/'.cache/adqa_logit_real_output'),
        '--manifest',str(ROOT/'.cache/adqa_logit_real_manifest/manifest.json')])
    original_sha=common.file_sha
    def reject_audio_hash(path):
        if Path(path).suffix.lower() in ('.wav','.flac','.mp3'):raise AssertionError('audio must never be hashed')
        return original_sha(path)
    with patch.object(common,'file_sha',side_effect=reject_audio_hash):rows,audit=inputs.data.prepare(args)
    records=inputs.describe(obj,rows)
    report=dict(status='PASS_REAL_ADQA_INPUTS_CPU',rows=len(records),audit=audit,
        widths=dict(min=min(r['readout']+1 for r in records),max=max(r['readout']+1 for r in records)),
        multiple_gold_ids=[r['id'] for r in records if len(r['gold_slots'])>1],
        audio_decoded=False,audio_content_hashed=False,weights_loaded=False,cuda='NOT_RUN',
        hidden_size=obj.model.text_model.model.config.hidden_size,query_heads=obj.model.text_model.model.config.num_attention_heads,
        kv_heads=obj.model.text_model.model.config.num_key_value_heads)
    report.update(source_sha256=arguments.source_identity(),seconds=time.monotonic()-started, historical_outputs_required=False)
    if arguments.source_identity()!=before:raise ValueError('source changed during input validation')
    common.write_json(ROOT/'audit_reports/samsone356m_adqa_logit_decomposition_real_inputs.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='audit'}),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
