"""Read-only official prompt and real ADQA3000 input/option checks; no weights."""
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
    p.add_argument('--mmau',type=Path,default=Path(r'C:\Xlance\assets\MMAU-main\MMAU-main\mmau-test-mini.json'))
    p.add_argument('--mmar',type=Path,default=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'))
    p.add_argument('--adqa-dir',type=Path,default=Path(r'C:\Xlance\assets\ADQA'))
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(d.resolve()) for d in a.dependency_dir]+[str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules['code']=m
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*x,**kw)):
        import torchaudio
    import torch
    from transformers import AutoTokenizer
    from samsone_stage1 import common,dataset
    common.offline();common.vendor();torch.set_num_threads(1)
    from samsone.inference.models import Samsone356M
    from samsone356m_twopass_option_orthograd_eval import arguments,data,registry,runtime
    started=time.monotonic()
    files=[*registry.PACKAGE.glob('*.py'),registry.PACKAGE/'run.sh',
           common.ROOT/'run_samsone356m_twopass_option_orthograd_eval_3090.sh',Path(__file__)]
    def sources():return {p.relative_to(ROOT).as_posix():common.file_sha(p) for p in files}
    before=sources()
    path=common.ROOT/'samsone356m_eval/assets/smollm2-360m'
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    config=json.loads((path/'config.json').read_text())
    mapping={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    shell=Samsone356M.__new__(Samsone356M);shell.device=torch.device('cpu')
    shell._original_to_pruned_token_id={v:k for k,v in mapping.items()}
    shell.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=types.SimpleNamespace(**config))))
    mmau,mmar=dataset.helpers();tasks={}
    old=json.loads((ROOT/'audit_reports/samsone356m_logitnorm_eval_local_prompts.json').read_text())
    for task,path in [('mmau',a.mmau),('mmar',a.mmar)]:
        records=mmau.load_official_records(path) if task=='mmau' else mmar.load_mmar_records(path)
        assert len(records)==1000
        assert common.file_sha(path)==old['tasks'][task]['metadata_sha256']
        catalog=[dict(row_index=i,id=str(r['id']),question=str(r['question']),
            prompt=mmau.build_fixed_order_prompt(str(r['question']),list(r['choices']))) for i,r in enumerate(records)]
        job=arguments.parse(['--step','12789','--benchmark',task])
        text=runtime.audit_inputs(shell,job,catalog)
        assert text['native_prompt_sha256']==old['tasks'][task]['text']['native_prompt_sha256']
        tasks[task]=dict(rows=1000,metadata_sha256=common.file_sha(path),text=text,
            scope='metadata order only; physical Parquet order/audio/full reference checked remotely')
    job=arguments.parse(['--step','12789','--benchmark','adqa','--dataset-dir',str(a.adqa_dir)])
    records,audit,catalog=data.prepare(job)
    previous=json.loads((ROOT/'audit_reports/adqa_local_20261208/report.json').read_text())
    assert len(catalog)==3000 and audit['metadata_sha256']==previous['metadata_sha256']
    assert audit['catalog_sha256']==previous['audio_catalog']['catalog_sha256']
    assert audit['empty_choice_rows']==1 and audit['duplicate_choice_rows']==75
    texts={}
    for step in registry.STEPS:
        job.step=step
        texts[str(step)]=runtime.audit_inputs(shell,job,catalog)
        assert texts[str(step)]['native_prompt_sha256']==previous['text']['native_prompt_sha256']
    score=data.adqa_score;probes=Counter()
    for sample in catalog:
        for index,choice in enumerate(sample['choices']):
            alias=score.native_choice_alias(choice)
            assert alias==data.adqa_data.normalized(shell._normalise_prompt(choice))
            if not data.adqa_data.normalized(choice):
                assert score.parse(f'{chr(97+index)})',sample['choices'])['reason']=='empty_choice_slot'
                probes['empty_slot_invalid']+=1;continue
            for kind,response in [('text',choice),('alias',alias),('label',f'{chr(97+index)})'),
                ('label_text',f'{chr(97+index)}) {choice}'),('label_alias',f'{chr(97+index)}) {alias}')]:
                parsed=score.parse(response,sample['choices'])
                assert parsed['status']=='RESOLVED',(sample['id'],kind,parsed)
                assert data.adqa_data.normalized(parsed['answer'])==data.adqa_data.normalized(choice)
                probes[kind]+=1
    assert common.file_sha(job.metadata_json)==audit['metadata_sha256']
    assert before==sources()
    tasks['adqa']=dict(rows=3000,dataset_audit=audit,texts_by_step=texts,parser_probes=dict(probes),
        scoring_policy=score.POLICY,original_metadata_audio_catalog_and_prompt_tokens_unchanged=True,
        scope='all encoded audio bytes/metadata/native BPE and five parser forms per nonempty choice; no audio decode/model inference')
    report=dict(status='PASS_LOCAL_OFFICIAL_INPUTS',tasks=tasks,source_raw_sha256=before,
        source_unchanged_during_run=True,source_sha256=arguments.source_identity(),seconds=time.monotonic()-started,
        checkpoint='NOT_LOADED',inference='NOT_RUN',cuda='NOT_RUN')
    common.write_json(ROOT/'audit_reports/samsone356m_twopass_option_orthograd_eval_inputs.json',report)
    print(json.dumps(dict(status=report['status'],rows={k:v['rows'] for k,v in tasks.items()},
        ADQA_parser_probes=dict(probes),seconds=report['seconds'])),flush=True)


if __name__=='__main__':
    main()
