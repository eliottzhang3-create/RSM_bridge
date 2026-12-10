"""Audit all local official MMAU/MMAR metadata prompts; no audio/model inference."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--mmau',type=Path,default=Path(r'C:\Xlance\assets\MMAU-main\MMAU-main\mmau-test-mini.json'))
    p.add_argument('--mmar',type=Path,default=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'))
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(p.resolve()) for p in a.dependency_dir]+[str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules['code']=m
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*x,**kw)):
        import torchaudio
    import torch
    from transformers import AutoTokenizer
    from samsone_stage1 import common,dataset
    common.offline();common.vendor()
    from samsone.inference.models import Samsone356M
    from samsone356m_hybrid_attn2_eval import arguments,registry,runtime
    mmau,mmar=dataset.helpers()
    assets=common.ROOT/'samsone356m_eval/assets/smollm2-360m'
    tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True)
    tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    prune=json.loads((common.PACKAGE/'prune_map.json').read_text())
    config=json.loads((assets/'config.json').read_text())
    obj=Samsone356M.__new__(Samsone356M);obj.device=torch.device('cpu')
    obj._original_to_pruned_token_id={int(v):int(k) for k,v in prune.items()}
    obj.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=types.SimpleNamespace(**config))))
    reports={}
    for task,path in [('mmau',a.mmau),('mmar',a.mmar)]:
        records=mmau.load_official_records(path) if task=='mmau' else mmar.load_mmar_records(path)
        assert len(records)==1000
        if task=='mmau':assert common.file_sha(path)==mmau.MMAU_METADATA_SHA256
        catalog=[dict(row_index=i,id=str(r['id']),question=str(r['question']),
            prompt=mmau.build_fixed_order_prompt(str(r['question']),list(r['choices']))) for i,r in enumerate(records)]
        job=arguments.parse(['--model','hybrid_attn2','--benchmark',task])
        result=runtime.audit_inputs(obj,job,catalog)
        for key in registry.MODELS:
            job.model=key
            assert result==runtime.audit_inputs(obj,job,catalog)
        # MMAU executes in parquet physical order. Check all possible first rows
        # so this metadata-only audit never assumes that order equals JSON order.
        widths=[52+len(obj._tokenize(obj._normalise_prompt(r['prompt'])+' answer: ')['input_ids'][0]) for r in catalog]
        assert max(widths)+2<=500
        reports[task]=dict(status='PASS_TEXT_ONLY',rows=1000,metadata_sha256=common.file_sha(path),
            text=result,all_possible_first_reference_rows_pass=True,both_models_same_prompt_and_boundary=True,
            max_reference_prompt_width=max(widths),
            order='metadata order for this audit; production retains original parquet/MMAR order',
            audio_and_reference_artifacts='NOT_READ_FULL_REMOTE_ADMISSION_REQUIRED')
    report=dict(status='PASS_LOCAL_OFFICIAL_METADATA_PROMPTS',tasks=reports,checkpoint='NOT_LOADED',
        inference='NOT_RUN',cuda='NOT_RUN',source_sha256=arguments.source_identity())
    common.write_json(ROOT/'audit_reports/samsone356m_hybrid_attn2_eval_local_prompts.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
