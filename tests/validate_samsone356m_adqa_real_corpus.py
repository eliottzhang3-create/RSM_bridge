"""Accept the ADQA adaptation on all real local rows; inference is an explicit fixture."""
import argparse
from collections import Counter
import contextlib
import copy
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

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', type=Path, default=Path(r'C:\Xlance\assets\ADQA'))
    p.add_argument('--dependency-dir', type=Path, action='append', default=[])
    a = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    sys.path[:0] = [str(d.resolve()) for d in a.dependency_dir] + [str(ROOT/'code/RSmol')]
    spec = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); sys.modules['code'] = module
    find_spec = importlib.util.find_spec
    with patch('importlib.util.find_spec', lambda name,*x,**kw: None if name=='torchaudio.lib._torchaudio' else find_spec(name,*x,**kw)):
        import torchaudio
    import torch
    from transformers import AutoTokenizer
    from samsone_stage1 import common
    common.offline(); common.vendor()
    from samsone.inference.models import Samsone356M
    from samsone356m_adqa_eval import arguments, benchmark, data, registry, runtime, scoring
    torch.set_num_threads(1)
    started = time.monotonic()
    files = [*registry.PACKAGE.glob('*.py'), registry.PACKAGE/'run.sh',
             ROOT/'code/RSmol/run_samsone356m_adqa_eval_3090.sh',
             ROOT/'code/RSmol/run_samsone356m_adqa_eval_4090.sh', Path(__file__)]
    def sources():
        return {str(f.relative_to(ROOT)).replace('\\','/'): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    before = sources()
    args = arguments.parse(['--model','original','--dataset-dir',str(a.dataset_dir)])
    records, audit, catalog = data.prepare(args)
    previous = json.loads((ROOT/'audit_reports/adqa_local_20261208/report.json').read_text(encoding='utf-8'))
    assert audit['metadata_sha256'] == previous['metadata_sha256']
    assert audit['catalog_sha256'] == previous['audio_catalog']['catalog_sha256']
    assert audit['rows'] == len(records) == len(catalog) == 3000
    assert audit['empty_choice_rows'] == 1 and audit['duplicate_choice_rows'] == 75
    assert catalog[370]['id'] == 'eval_0371' and catalog[370]['choices'] == ['', 'Entered', 'Did not enter']

    tokens_path = ROOT/'code/RSmol/samsone356m_eval/assets/smollm2-360m'
    tokenizer = AutoTokenizer.from_pretrained(tokens_path, local_files_only=True)
    tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    prune = {int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    config = json.loads((tokens_path/'config.json').read_text())
    shell = Samsone356M.__new__(Samsone356M)
    shell.device = torch.device('cpu')
    shell._original_to_pruned_token_id = {v:k for k,v in prune.items()}
    shell.model = types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
        model=types.SimpleNamespace(config=types.SimpleNamespace(**config))))
    text = {}
    for key in registry.MODELS:
        text[key] = runtime.audit_inputs(shell, types.SimpleNamespace(model=key), catalog)
        assert text[key]['native_prompt_sha256'] == previous['text']['native_prompt_sha256']

    probes = Counter()
    for sample in catalog:
        choices = sample['choices']
        for i, choice in enumerate(choices):
            alias = scoring.native_choice_alias(choice)
            assert alias == data.normalized(shell._normalise_prompt(choice))
            if not data.normalized(choice):
                assert scoring.parse(f'{chr(97+i)})', choices)['reason'] == 'empty_choice_slot'
                probes['empty_original_slot_invalid'] += 1
                continue
            for name, response in [('choice_text', choice), ('native_alias', alias),
                ('explicit_label', f'{chr(97+i)})'), ('explicit_label_text', f'{chr(97+i)}) {choice}'),
                ('explicit_label_alias', f'{chr(97+i)}) {alias}')]:
                parsed = scoring.parse(response, choices)
                assert parsed['status'] == 'RESOLVED', (sample['id'], name, parsed)
                assert data.normalized(parsed['answer']) == data.normalized(choice), (sample['id'], name, parsed)
                if name.startswith('explicit_label'):
                    assert parsed['choice_index'] == i, (sample['id'], name, parsed)
                probes[name] += 1
        assert scoring.parse(sample['answer'], choices)['status'] == 'RESOLVED'
        assert scoring.parse(scoring.native_choice_alias(sample['answer']), choices)['status'] == 'RESOLVED'
        probes['gold_text'] += 1
        probes['native_gold_alias'] += 1
    print(json.dumps(dict(event='REAL_CORPUS_PARSER_PASS', rows=len(catalog), probes=dict(probes))), flush=True)

    # The following fixture deliberately emits known responses derived from the
    # real choices. No model predicts these; 2997/3000 is an acceptance expectation,
    # never an experimental accuracy. Production generate receives no GT argument.
    by_path = {str((a.dataset_dir/s['audio_path']).resolve()):s for s in catalog}
    models = {}
    env = dict(status='ENVIRONMENT_READY', checks=[], torch_cuda_build=None,
               fixture='No production environment/checkpoint/CUDA check')
    fixture_model = dict(checkpoint_sha256='CHECKPOINT_NOT_LOADED_FIXTURE', tokenizer={'fixture':True},
                         whisper_config={'fixture':True}, text_config=config)
    base_temp = (ROOT/'.adqa_real_corpus_validation').resolve()
    assert base_temp.is_relative_to(ROOT.resolve())
    base_temp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='run_', dir=base_temp) as temp:
        for key in registry.MODELS:
            job = arguments.parse(['--model',key,'--dataset-dir',str(a.dataset_dir),
                                   '--output-dir',str(Path(temp)/key)])
            calls = []
            def generate(_instance, paths, prompt, *, question, observers=True, verify_cache=False):
                sample = by_path[str(Path(paths[0]).resolve())]
                assert prompt == sample['prompt'] and question == sample['question']
                calls.append(sample['id'])
                gold = next(i for i,c in enumerate(sample['choices']) if data.normalized(c)==data.normalized(sample['answer']))
                response = (scoring.native_choice_alias(sample['answer']) if key=='delta_reentry_sigmoid0'
                            else f'{chr(97+gold)})' if key=='full' else sample['answer'])
                response = {0:'',1:'z)',370:'a)'}.get(sample['row_index'],response)
                result = dict(generated_text=response, generated_token_ids=[1,0], stop_reason='eos_token',
                    prompt_token_ids=[7,8], prefix={'fixture':'NOT_A_MODEL_PREFIX'})
                if verify_cache:
                    result['cache_reference'] = dict(status='PASS', fixture='NOT_A_NUMERICAL_CHECK')
                return result
            shell._adqa_eval_model = key
            model = {**fixture_model,'adqa_target':{'model':key,'fixture':True}}
            def contexts(generator):
                stack = contextlib.ExitStack()
                stack.enter_context(patch.object(benchmark.environment,'check',return_value=env))
                stack.enter_context(patch.object(runtime,'construct',return_value=(shell,model)))
                stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                return stack
            with contexts(generate):
                result = benchmark.run(job)
            assert result['status']=='PASS', result
            assert result['rows_completed']==3000 and len(calls)==3001
            assert result['scoring']['correct']==2997 and result['scoring']['total']==3000
            assert result['scoring']['invalid']==3 and result['scoring']['empty']==1
            assert result['scoring']['policy']==scoring.POLICY
            predictions = json.loads((job.output_dir/'predictions.json').read_text())
            assert predictions[370]['parsed']['reason']=='empty_choice_slot'
            for index in (415,1879):
                assert predictions[index]['correct'], predictions[index]
            with (job.output_dir/'predictions.csv').open(encoding='utf-8',newline='') as stream:
                exported = list(csv.DictReader(stream))
            assert len(exported)==3000
            for i, row in enumerate(exported):
                assert row['question']==catalog[i]['id']
                assert (row['answer']=='' if i in (0,1,370) else row['answer'] in catalog[i]['choices'])
            raw_sha = common.file_sha(job.output_dir/'raw_generations.jsonl')
            def no_regeneration(*x,**kw):
                raise AssertionError('completed real rows regenerated')
            with contexts(no_regeneration):
                resumed = benchmark.run(job)
            assert resumed['status']=='PASS' and resumed['rows_reused']==3000
            assert common.file_sha(job.output_dir/'raw_generations.jsonl')==raw_sha
            models[key] = dict(status='PASS_CONTROL_FLOW_WITH_RESPONSE_FIXTURES', rows=3000,
                rows_reused=3000, invalid_fixture_responses=3, csv_original_candidates=True,
                inference='NOT_RUN', checkpoints='NOT_LOADED', cache_probe='FIXTURE_NOT_NUMERICAL_EVIDENCE')
            print(json.dumps(dict(event='REAL_CORPUS_PIPELINE_PASS', model=key, rows=3000)), flush=True)
    after = sources()
    assert before == after
    assert common.file_sha(args.metadata_json) == audit['metadata_sha256']
    report = dict(status='PASS_LOCAL_REAL_CORPUS_CPU', metadata_sha256=audit['metadata_sha256'],
        dataset_audit=audit, text_audits=text, parser_probes=dict(probes), scoring_policy=scoring.POLICY,
        pipeline=models, production_source_unchanged=True, source_raw_sha256=after,
        original_audit_metadata_and_catalog_unchanged=True,
        original_audio_decode_audit='audit_reports/adqa_local_20261208/report.json; all3000 native audio preprocessing passed before this text/scoring-only fix; audio source unchanged',
        inference='NOT_RUN_RESPONSE_FIXTURES_ONLY', checkpoints='REMOTE_ONLY_NOT_LOADED',
        cuda='NOT_RUN', remote_submission='NOT_RUN', seconds=time.monotonic()-started)
    common.write_json(ROOT/'audit_reports/samsone356m_adqa_real_corpus_validation.json',report)
    print(json.dumps({k:report[k] for k in ('status','metadata_sha256','parser_probes','seconds')}),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
