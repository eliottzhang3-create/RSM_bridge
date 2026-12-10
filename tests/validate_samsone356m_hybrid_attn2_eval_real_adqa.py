"""Real ADQA3000 acceptance; parameter-free tokenizer and explicit response fixtures."""
import argparse
from collections import Counter
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import sysconfig
import tempfile
import time
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,default=Path(r'C:\Xlance\assets\ADQA'))
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules['code']=m
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*x,**kw)):
        import torchaudio
    import torch
    from transformers import AutoTokenizer
    from samsone_stage1 import common
    common.offline();common.vendor();torch.set_num_threads(1)
    from samsone.inference.models import Samsone356M
    from samsone356m_hybrid_attn2_eval import arguments,benchmark,data,registry,runtime
    score=data.adqa_score
    started=time.monotonic()
    files=[*registry.PACKAGE.glob('*.py'),registry.PACKAGE/'run.sh',
           common.ROOT/'run_samsone356m_hybrid_attn2_eval_3090.sh',Path(__file__)]
    def sources():return {p.relative_to(ROOT).as_posix():common.file_sha(p) for p in files}
    before=sources()
    args=arguments.parse(['--model','hybrid_attn2','--benchmark','adqa','--dataset-dir',str(a.dataset_dir)])
    records,audit,catalog=data.prepare(args)
    previous=json.loads((ROOT/'audit_reports/adqa_local_20261208/report.json').read_text(encoding='utf-8'))
    assert audit['metadata_sha256']==previous['metadata_sha256']
    assert audit['catalog_sha256']==previous['audio_catalog']['catalog_sha256']
    assert len(catalog)==3000 and audit['empty_choice_rows']==1 and audit['duplicate_choice_rows']==75
    path=common.ROOT/'samsone356m_eval/assets/smollm2-360m'
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    config=json.loads((path/'config.json').read_text())
    mapping={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    shell=Samsone356M.__new__(Samsone356M);shell.device=torch.device('cpu')
    shell._original_to_pruned_token_id={v:k for k,v in mapping.items()}
    shell.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=types.SimpleNamespace(**config))))
    text=runtime.audit_inputs(shell,args,catalog)
    assert text['native_prompt_sha256']==previous['text']['native_prompt_sha256']
    probes=Counter()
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
                assert parsed['status']=='RESOLVED', (sample['id'],kind,parsed)
                assert data.adqa_data.normalized(parsed['answer'])==data.adqa_data.normalized(choice)
                probes[kind]+=1
    base=(ROOT/'.nested_eval_test_runtime').resolve();base.mkdir(exist_ok=True)
    models={}
    for key in registry.MODELS:
        with tempfile.TemporaryDirectory(prefix='real_adqa_',dir=base) as temp:
            job=arguments.parse(['--model',key,'--benchmark','adqa','--dataset-dir',str(a.dataset_dir),'--output-dir',str(Path(temp)/'out')])
            by_path={str((a.dataset_dir/s['audio_path']).resolve()):s for s in catalog};calls=[]
            def generate(_model,paths,prompt,*,question,observers=True,verify_cache=False):
                s=by_path[str(Path(paths[0]).resolve())]
                assert prompt==s['prompt'] and question==s['question']
                calls.append(s['id'])
                # Deliberately known fixture responses; this is not model accuracy.
                response=score.native_choice_alias(s['answer'])
                response={0:'',1:'z)',370:'a)'}.get(s['row_index'],response)
                value=dict(generated_text=response,generated_token_ids=[1,0],prompt_token_ids=[7,8],
                    prefix={'fixture':'NOT_MODEL_PREFIX'},stop_reason='eos_token')
                if verify_cache:value['cache_reference']={'status':'PASS','fixture':'NOT_NUMERICAL_EVIDENCE'}
                return value
            model=dict(checkpoint_sha256='NOT_LOADED_FIXTURE',s2_restore={'fixture':True},tokenizer={'fixture':True},
                text_config=config,whisper_config={'fixture':True})
            def contexts(generator):
                stack=contextlib.ExitStack()
                stack.enter_context(patch.object(benchmark.environment,'check',return_value={'status':'ENVIRONMENT_READY','checks':[]}))
                stack.enter_context(patch.object(runtime,'construct',return_value=(shell,model)))
                stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                return stack
            with contexts(generate):result=benchmark.run(job)
            assert result['status']=='PASS',result
            assert result['rows_completed']==3000 and len(calls)==3001
            assert result['scoring']['total']==3000 and result['scoring']['correct']==2997 and result['scoring']['invalid']==3
            assert result['scoring']['policy']==score.POLICY
            predictions=json.loads((job.output_dir/'predictions.json').read_text())
            assert predictions[370]['parsed']['reason']=='empty_choice_slot'
            for index in (415,1879):assert predictions[index]['correct']
            with (job.output_dir/'predictions.csv').open(encoding='utf-8',newline='') as stream:csv_rows=list(csv.DictReader(stream))
            assert len(csv_rows)==3000
            for i,r in enumerate(csv_rows):
                assert r['question']==catalog[i]['id']
                assert r['answer']=='' if i in (0,1,370) else r['answer'] in catalog[i]['choices']
            raw_sha=common.file_sha(job.output_dir/'raw_generations.jsonl')
            def fail(*x,**kw):raise AssertionError('completed real rows regenerated')
            with contexts(fail):resumed=benchmark.run(job)
            assert resumed['status']=='PASS' and resumed['rows_reused']==3000
            assert raw_sha==common.file_sha(job.output_dir/'raw_generations.jsonl')
        models[key]=dict(status='PASS',text=runtime.audit_inputs(shell,job,catalog),rows=3000,completed_resume=True)
    assert before==sources()
    assert common.file_sha(job.metadata_json)==audit['metadata_sha256']
    report=dict(status='PASS_LOCAL_REAL_ADQA_CPU',rows=3000,metadata_sha256=audit['metadata_sha256'],
        catalog_sha256=audit['catalog_sha256'],text=text,parser_probes=dict(probes),scoring_policy=score.POLICY,
        dataset_audit=audit,models=models,source_raw_sha256=before,source_unchanged_during_run=True,
        original_metadata_audio_catalog_and_prompt_tokens_unchanged=True,
        pipeline='complete3000 + completed resume; unchanged CSV/raw; 3 deliberately invalid fixtures remain in denominator',
        inference='NOT_RUN_EXPLICIT_RESPONSE_FIXTURES',checkpoint='REMOTE_ONLY_NOT_LOADED',cuda='NOT_RUN',
        original_audio_decode_evidence='audit_reports/adqa_local_20261208/report.json; all3000 full native frontend passed; current encoded content unchanged',
        seconds=time.monotonic()-started)
    common.write_json(ROOT/'audit_reports/samsone356m_hybrid_attn2_eval_real_adqa.json',report)
    print(json.dumps({k:report[k] for k in ('status','rows','metadata_sha256','parser_probes','seconds')}),flush=True)


if __name__=='__main__':
    main()
