"""Real ADQA3000 native prompt/region admission and optional read-only historical990 confirmation."""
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
    p.add_argument('--prior-dir',type=Path,default=Path('C:/Xlance/assets/InnerAnalysis/samsone356m_loop_adqa_mmar_analysis_fp32_step12789_v1/adqa'))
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
    from samsone356m_adqa_state_transfer import arguments,inputs,metrics
    started=time.monotonic();before=arguments.source_identity()
    assets=common.ROOT/'samsone356m_eval/assets/smollm2-360m'
    obj=Samsone356M.__new__(Samsone356M);obj.device=torch.device('cpu')
    tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True);tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    mapping=json.loads((common.PACKAGE/'prune_map.json').read_text());obj._original_to_pruned_token_id={int(v):int(k) for k,v in mapping.items()}
    obj.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=AutoConfig.from_pretrained(assets,local_files_only=True))))
    args=arguments.parse(['adqa','--dataset-dir',str(a.dataset_dir),'--output-dir',str(ROOT/'.cache/adqa_transfer_real_output'),
        '--manifest',str(ROOT/'.cache/adqa_transfer_real_manifest/manifest.json')])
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
    prior={}
    for model,exit in (('full','Full'),('loop','T3')):
        path=a.prior_dir/model/'questions.jsonl'
        if not path.is_file():raise FileNotFoundError('historical diagnostic needs local questions.jsonl: '+str(path))
        selected=[];historical_selected=[]
        with path.open(encoding='utf-8') as stream:
            for i,line in enumerate(stream):
                old=json.loads(line);r=records[i]
                if (old['row_index']!=i or old['sample']['id']!=r['id'] or old['record_sha256']!=common.sha({k:v for k,v in old.items() if k!='record_sha256'})
                        or old['generation']['prompt_token_ids']!=r['prompt_ids'] or old['generation']['prompt_normalized']!=r['prompt_normalized']):
                    raise ValueError('historical sample/prompt/native token/checksum differs')
                z=np.full(34111,-1000.)
                readout=old['protocols']['native']['exits'][exit]
                for j,token in enumerate(r['candidate_token_ids']):
                    if token is not None:z[token]=readout['label_logits'][j]
                d=metrics.from_vector(z,r)
                if d['correct']:selected.append(r['id'])
                if readout['correct_label']:historical_selected.append(r['id'])
        if i+1!=3000 or selected!=historical_selected:raise ValueError('historical native first-letter selection differs under valid-only slots')
        prior[model]=dict(correct=len(selected),selected_ids=selected,raw_sha256=common.file_sha(path))
    if prior['full']['correct']!=990 or prior['loop']['correct']!=976:raise ValueError('unexpected historical native first-letter counts')
    report.update(historical_native_first_letter=prior,historical_all3000_prompt_ids_identical=True,
        source_sha256=arguments.source_identity(),seconds=time.monotonic()-started)
    if arguments.source_identity()!=before:raise ValueError('source changed during input validation')
    common.write_json(ROOT/'audit_reports/samsone356m_adqa_state_transfer_real_inputs.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('audit','historical_native_first_letter')}),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
