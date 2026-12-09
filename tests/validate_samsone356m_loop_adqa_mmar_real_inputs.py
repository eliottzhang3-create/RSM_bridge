"""Parameter-free real ADQA3000/MMAR1000 text and slot audit; no audio decoding."""
import argparse
from collections import Counter
import hashlib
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
    p.add_argument('--adqa-dir',type=Path,default=Path('C:/Xlance/assets/ADQA'))
    p.add_argument('--mmar-dir',type=Path,default=Path('C:/Xlance/assets/MMAR'))
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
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
    from samsone_stage1.dataset import helpers
    from samsone356m_loop_adqa_mmar_analysis import arguments,config,data
    from samsone356m_adqa_eval.scoring import parse,native_choice_alias
    started=time.monotonic();before=config.source_identity()
    assets=common.ROOT/'samsone356m_eval/assets/smollm2-360m'
    tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True)
    tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    mapping={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    obj=Samsone356M.__new__(Samsone356M);obj.device=torch.device('cpu')
    obj._original_to_pruned_token_id={v:k for k,v in mapping.items()}
    obj.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=AutoConfig.from_pretrained(assets,local_files_only=True))))
    original_sha=common.file_sha
    def reject_audio_hash(path):
        if Path(path).suffix.lower() in ('.wav','.flac','.mp3'):raise AssertionError('no audio hashing in this experiment')
        return original_sha(path)
    args=arguments.resolve(arguments.parser().parse_args(['--dataset','adqa','--model','loop','--dataset-dir',str(a.adqa_dir)]))
    with patch.object(common,'file_sha',side_effect=reject_audio_hash):catalog,audit=data.prepare(args)
    descriptions,text=data.audit_prompts(obj,catalog)
    previous=json.loads((ROOT/'audit_reports/adqa_local_20261208/report.json').read_text(encoding='utf-8'))
    assert audit['assets']['metadata_sha256']==previous['metadata_sha256']
    fingerprints=[dict(id=r['id'],prompt_normalized=d['native']['normalized'],prompt_token_ids=d['native']['token_ids']) for r,d in zip(catalog,descriptions)]
    assert common.sha(fingerprints)==previous['text']['native_prompt_sha256']
    probes=Counter()
    for row in catalog:
        assert row['gold_slots']
        for j,c in enumerate(row['choices']):
            if not c.strip():
                assert parse(chr(97+j)+')',row['choices'])['reason']=='empty_choice_slot';probes['empty_invalid']+=1
            else:
                for response in (c,native_choice_alias(c),chr(97+j)+')'):
                    parsed=parse(response,row['choices']);assert parsed['status']=='RESOLVED' and j in parsed['choice_indices']
                    probes['nonempty_candidate_forms']+=1
    adqa_result=dict(status='PASS_REAL_ADQA_INPUTS',rows=len(catalog),audit=audit,text=text,
        native_prompt_matches_previous_audit=True,multiple_gold_rows=[r['id'] for r in catalog if len(r['gold_slots'])>1],probes=dict(probes))
    mmau,mmar=helpers();meta=a.mmar_dir/'MMAR-meta.json';records=mmar.load_mmar_records(meta)
    assert len(records)==1000 and len({str(r['id']) for r in records})==1000
    assert mmau._canonical_sha256(sorted(str(r['id']) for r in records))==mmar.MMAR_ID_SET_SHA256
    assert dict(Counter(r['category'] for r in records))==mmar.EXPECTED_CATEGORIES
    mmar_catalog=[]
    for i,r in enumerate(records):
        choices=r['choices'];gold=[j for j,c in enumerate(choices) if c.strip() and data.adqa.normalized(c)==data.adqa.normalized(r['answer'])]
        mmar_catalog.append(dict(id=str(r['id']),row_index=i,question=r['question'],choices=choices,answer=r['answer'],
            prompt=mmau.build_fixed_order_prompt(r['question'],choices),gold_slots=gold,semantic_groups=data.groups(choices),
            nonempty_slots=[j for j,c in enumerate(choices) if c.strip()]))
    _,mmar_text=data.audit_prompts(obj,mmar_catalog)
    mmar_result=dict(status='PASS_REAL_MMAR_METADATA_TEXT',rows=1000,metadata_sha256=common.file_sha(meta),text=mmar_text,
        gold_available=sum(bool(r['gold_slots']) for r in mmar_catalog),gold_unavailable=[r['id'] for r in mmar_catalog if not r['gold_slots']],
        category_counts=dict(Counter(r['category'] for r in records)),
        audio_path_admission='NOT_RUN_LOCAL_AUDIO_ONLY_TAR; production worker checks actual resolved files')
    assert before==config.source_identity()
    result=dict(status='PASS_REAL_INPUTS_CPU',seconds=time.monotonic()-started,adqa=adqa_result,mmar=mmar_result,
        source_sha256=before,weights_loaded=False,audio_decoded=False,audio_content_hashed=False,
        cuda='NOT_RUN',production_checkpoint='REMOTE_ONLY_NOT_RUN')
    path=ROOT/'audit_reports/samsone356m_loop_adqa_mmar_real_inputs.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],adqa_rows=3000,mmar_rows=1000,
        adqa_widths=text['widths'],mmar_widths=mmar_text['widths'],mmar_gold_available=mmar_result['gold_available'])),flush=True)


if __name__=='__main__':main()
