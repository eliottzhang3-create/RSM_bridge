"""Acceptance evidence; actual production weights/data/CUDA/vc are not available locally."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_attention_knockout import config,arguments,spans,inputs,gold,paths,runtime,metrics,storage,admission,worker,results,analyze,compare,submit,evaluate
import test_samsone356m_eval as native_tests
import test_samsone356m_s2_eval as s2_tests
import test_samsone_eval as original_tests

ROOT=Path(__file__).resolve().parents[1]
BAD_GT=dict(id='BV1NtQuYTELJ_00-00-00_00-00-26',
            question='In the video, there is an American and a Colombian, which nationality is answering the question?',
            choices=['American','Colombian'],answer='American\nColombian')


def tokens():
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    tokenizer=AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True)
    mapping={int(v):int(k) for k,v in inputs.read(common.PACKAGE/'prune_map.json').items()}
    return tokenizer,mapping,Samsone356M._normalise_prompt


def record(index=0):
    value=dict(index=index,id=f'id{index}',source_index=index,group='Signal Layer',
               audio={'path':'fixture'},question='sound?',choices=['red','','blue'],
               candidate_token_ids=[1,None,2],choice_valid_mask=[True,False,True],gold_index=0,
               option_union=[54,55,58,59],option_positions=[[54,55],[],[58,59]],readout=66)
    value['record_sha256']=common.sha(value)
    return value


def process_fixture(folder,model='original',task='mmar',rows=12):
    argv=[model,task,'--output-root',str(folder/'out'),'--manifest',str(folder/'data/manifest.json'),'--bootstrap-repeats','32']
    a=arguments.parse(argv)
    records=[]
    audio=folder/'same.wav';audio.parent.mkdir(parents=True,exist_ok=True);audio.write_bytes(b'explicit_fixture_audio')
    for i in range(rows):
        r=record(i);r['group']=('Signal Layer','Perception Layer','Semantic Layer','Cultural Layer')[i%4] if task=='mmar' else ('audiocaps_mcq','clotho_mcq')[i%2]
        r['audio']={'path':str(audio)}
        r['record_sha256']=common.sha({k:v for k,v in r.items() if k!='record_sha256'});records.append(r)
    body=dict(schema='knockout_inputs_v4',task=task,protocol=config.protocol(),sources={},records=records,
              audit=dict(included=rows,excluded=[{'id':'excluded_yesno','reason':'user_excluded_yesno'}] if task!='mmar' else []))
    manifest=dict(body,manifest_sha256=common.sha(body))
    from transformers import LlamaConfig,WhisperConfig
    audit=dict(original_tests.MODEL,checkpoint_sha256=model+'_checkpoint',initial_checkpoint_sha256='released',state_sha256=model+'_values',
               text_config=LlamaConfig().to_dict(),whisper_config=WhisperConfig().to_dict())
    env=dict(status='ENVIRONMENT_READY',checks=[dict(component='torch',version='explicit_fixture')],torch_cuda_build='fixture')
    binding=admission.identity(a,manifest,audit,env)
    with storage.output_lock(a.output_dir):storage.claim_output(a.output_dir,binding)
    common.write_json(a.output_dir/'input_manifest.json',manifest)
    payload=folder/f'{model}-{task}-fixture.json';common.write_json(payload,dict(argv=argv,model=audit,env=env))
    return a,argv,manifest,binding,audit,payload


class SpanAndInputs(unittest.TestCase):
    def test_real_tokenizer_native_normalization_offsets_empty_slots_and_label_ids(self):
        tokenizer,mapping,normalize=tokens()
        choices=['Red---bird','# rain ###','','Sound with café']
        built=spans.build('Why CAFÉ?    Check ### ---.',choices,tokenizer,mapping,normalize)
        self.assertEqual(built['prompt_normalized'],normalize(built['prompt'])+' answer: ')
        self.assertEqual(built['candidate_token_ids'],[55,56,None,58])
        self.assertEqual(built['choice_valid_mask'],[True,True,False,True]);self.assertEqual(built['option_positions'][2],[])
        self.assertEqual(built['readout'],52+len(built['prompt_ids'])-1)
        self.assertTrue(all(i<built['readout'] for i in built['option_union']))
        for indices in built['option_positions']:
            for absolute in indices:self.assertTrue(built['token_groups'][absolute-52].startswith('option:'))
        self.assertEqual(built['prompt_original_ids'],tokenizer.encode(built['prompt_normalized']))
        with self.assertRaises(ValueError):spans.build('x',['','red'],tokenizer,mapping,normalize)

    def test_gold_mapping_no_fuzzy_and_no_ambiguous_body(self):
        self.assertEqual(inputs.gold_slot('red',['red','','blue']),0)
        self.assertEqual(inputs.gold_slot('C) blue',['red','','blue']),2)
        with self.assertRaises(ValueError):inputs.gold_slot('red',['red','red'])
        with self.assertRaises(ValueError):inputs.gold_slot('maybe red',['red','blue'])
        with self.assertRaises(ValueError):inputs.gold_slot('B',['red','','blue'])

    def test_complete1000_mmar_actual_data_freeze_and_changed_input_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);old,rows=original_tests.FullEvaluation().fixtures(folder/'inputs','mmar')
            for i,r in enumerate(rows):r['category']=next(g for g,n in config.MMAR_GROUPS.items() if i<sum(list(config.MMAR_GROUPS.values())[:list(config.MMAR_GROUPS).index(g)+1]))
            rows[-1].update(copy.deepcopy(BAD_GT))
            rows[-2].update(choices=['American','Colombian'],answer='Colombian')
            common.write_json(old.metadata_json,rows)
            a=arguments.parse(['original','mmar','--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
                               '--evaluation-script',str(old.evaluation_script),'--manifest',str(folder/'frozen/manifest.json'),
                               '--output-dir',str(folder/'results')])
            _,mmar=__import__('samsone_stage1.dataset',fromlist=['helpers']).helpers()
            real_sha=common.file_sha
            def metadata_only(path):
                if Path(path).suffix.lower() in ('.wav','.flac','.mp3','.ogg'):raise AssertionError('audio hashing prohibited')
                return real_sha(path)
            with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}),patch.object(common,'file_sha',side_effect=metadata_only):
                manifest=inputs.ensure(a)
                (old.audio_root/'shared.wav').write_bytes(b'changed audio bytes are intentionally not verified')
                self.assertEqual(inputs.ensure(a),manifest)
                inputs.verify_sources(manifest)
            self.assertEqual(len(manifest['records']),999);inputs.verify(manifest)
            self.assertTrue(all('audio_source_sha256' not in r for r in manifest['records']))
            self.assertEqual(manifest['protocol']['audio_hash_verification'],'disabled_user_requested')
            self.assertEqual(manifest['records'][0]['choices'],['red','','blue'])
            self.assertEqual(manifest['records'][-1]['gold_index'],1)
            self.assertEqual(manifest['records'][-1]['original_record']['answer'],'Colombian')
            self.assertEqual(manifest['audit']['excluded'][0]['id'],BAD_GT['id'])
            self.assertEqual(manifest['audit']['excluded'][0]['answer'],'American\nColombian')
            self.assertEqual(manifest['audit']['source_rows'],1000)
            self.assertEqual(manifest['records'][-1]['candidate_token_ids'],[55,56])
            before=a.manifest.read_bytes()
            rows[0]['question']='Changed question';common.write_json(old.metadata_json,rows)
            with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}),self.assertRaises(ValueError):inputs.ensure(a)
            self.assertEqual(before,a.manifest.read_bytes())

    def test_fixed5000_mcq_only_no_resampling_original_order_and_repeated_bodies_gold(self):
        from mizar_s1_ced_reasonaqa5000_eval import sample,config as legacy
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);data=folder/'inputs';data.mkdir();audio=data/'clip.wav';audio.write_bytes(b'original encoded')
            raw=[]
            for category,subtype in zip(legacy.POOL_COUNTS,('AudioCaps-MCQ.json','Clotho-MCQ.json','ClothoAQA.json')):
                raw.extend(dict(input='Which sound? a) red b) red c) blue d) wind',
                                answer='yes' if category=='clotho_aqa_yesno' else 'B) red',
                                filepath1='clip.wav',filepath2='',subtype=subtype) for _ in range(legacy.POOL_COUNTS[category]))
            source=data/'source.json';test=data/'test.json';common.write_json(test,raw)
            original=sample.build_manifest(test)
            bad=next(r for r in original['records'] if r['category']!='clotho_aqa_yesno')
            raw[bad['source_row_index']]['answer']='B) not an original option'
            common.write_json(test,raw)
            original=sample.build_manifest(test);common.write_json(source,original);rows=original['records']
            a=arguments.parse(['original','reasonaqa_mcq','--source-manifest',str(source),'--test-json',str(test),
                               '--audio-manifest',str(folder/'absent.json'),'--audiocaps-root',str(data),'--clotho-root',str(data),
                               '--output-dir',str(folder/'out'),'--manifest',str(folder/'frozen/manifest.json')])
            records,audit,_=inputs.raw_records(a)
            self.assertEqual(len(records),5000-original['sample_category_counts']['clotho_aqa_yesno']-1)
            self.assertEqual(len(audit['excluded']),original['sample_category_counts']['clotho_aqa_yesno']+1)
            self.assertEqual([r['source_index'] for r in records],[i for i,r in enumerate(rows) if r['category']!='clotho_aqa_yesno' and r['id']!=bad['id']])
            self.assertEqual([r['id'] for r in audit['excluded'] if r['reason']=='gt_not_unique_valid_option'],[bad['id']])
            self.assertTrue(all(r['gold_index']==1 for r in records))
            self.assertEqual(audit['source_ids'],[r['id'] for r in rows])

    def test_real_double_gt_excluded_no_correction_and_valid_two_options_retained(self):
        rows=[copy.deepcopy(BAD_GT),dict(BAD_GT,id='valid-two',answer='Colombian'),
              dict(BAD_GT,id='duplicate',choices=['red','red'],answer='red'),
              dict(BAD_GT,id='empty-gt',answer=''),dict(BAD_GT,id='empty-slot',answer='C')]
        before=copy.deepcopy(rows)
        retained,audit=gold.audit_rows(rows)
        self.assertEqual([(i,r['id'],target) for i,r,target in retained],[(1,'valid-two',1)])
        self.assertEqual([r['source_index'] for r in audit['excluded']],[0,2,3,4])
        self.assertEqual(audit['excluded'][0]['original_record'],BAD_GT)
        self.assertEqual(rows,before);self.assertEqual(audit['retained_rows'],1)
        self.assertNotIn('corrections',audit)

    def test_remote_aliases_exact_home_boundary_and_forwarded_assets(self):
        alias='/mnt/cloudstorfs/sjtu_home/jinwei.zhang'
        for suffix in ('','/data/MMAR/audio.wav','/code/RSLAM/code/RSmol/assets'):
            self.assertEqual(paths.canonical(alias+suffix),paths.HOME+suffix)
            self.assertEqual(paths.canonical(paths.HOME+suffix),paths.HOME+suffix)
        for untouched in (alias+'2/data.wav','/mnt/cloudstorfs/other/data.wav','openai/whisper-tiny','/other/file'):
            self.assertEqual(paths.canonical(untouched),untouched)
        a=arguments.parse(['full_s2','mmar','--text-model-dir',alias+'/text','--whisper-dir',alias+'/whisper'])
        b=arguments.parse(arguments.forwarded(a))
        self.assertEqual(a.text_model_dir,paths.HOME+'/text');self.assertEqual(a.whisper_dir,paths.HOME+'/whisper')
        self.assertEqual(arguments.forwarded(a),arguments.forwarded(b))

    def test_two_fresh_processes_freeze_same1000_with_different_mount_views_and_hash_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);old,rows=original_tests.FullEvaluation().fixtures(folder/'inputs','mmar')
            for i,r in enumerate(rows):r['category']=next(g for g,n in config.MMAR_GROUPS.items() if i<sum(list(config.MMAR_GROUPS.values())[:list(config.MMAR_GROUPS).index(g)+1]))
            common.write_json(old.metadata_json,rows)
            argv=['original','mmar','--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
                  '--evaluation-script',str(old.evaluation_script),'--manifest',str(folder/'frozen/manifest.json'),
                  '--output-dir',str(folder/'results')]
            real=old.audio_root.as_posix();alias=(folder/'different_mount').as_posix()
            code="import sys,json;sys.path[:0]="+repr([str(common.ROOT),*sys.path])+"\n"+\
                "from validate_samsone356m_layer_reversion import bootstrap;bootstrap()\n"+\
                "from pathlib import Path\nfrom unittest.mock import patch\nfrom samsone_stage1 import dataset\n"+\
                "from samsone356m_attention_knockout import arguments,inputs,paths\n"+\
                "paths.HOME="+repr(real)+";paths.ALIASES=(paths.HOME,"+repr(alias)+")\n"+\
                "a=arguments.parse("+repr(argv)+");_,mmar=dataset.helpers();resolve=mmar.resolve_mmar_audio_path\n"+\
                "def observed(root,raw):\n p=resolve(root,raw);return sys.argv[1]+'/'+p.relative_to(Path(paths.HOME)).as_posix()\n"+\
                "with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}),patch.object(mmar,'resolve_mmar_audio_path',side_effect=observed):\n"+\
                " m=inputs.ensure(a)\nprint(json.dumps({'sha':m['manifest_sha256'],'audio':m['records'][0]['audio']}))\n"
            completed=[]
            for mount,seed in ((real,'11'),(alias,'97')):
                result=subprocess.run([sys.executable,'-I','-B','-c',code,mount],capture_output=True,text=True,
                                      env={**os.environ,'PYTHONHASHSEED':seed,'CUDA_VISIBLE_DEVICES':''})
                self.assertEqual(result.returncode,0,result.stderr);completed.append(json.loads(result.stdout.splitlines()[-1]))
            self.assertEqual(completed[0],completed[1])
            self.assertTrue(completed[0]['audio']['path'].startswith(real+'/'))
            self.assertNotEqual(common.sha({'path':real+'/x.wav'}),common.sha({'path':alias+'/x.wav'}))

    def test_input_mismatch_diagnostics_preserve_frozen_files_and_reject_real_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a,_,manifest,_,_,_=process_fixture(folder)
            inputs.freeze(a,manifest);owner=a.manifest.parent/'run_config.json'
            before=(a.manifest.read_bytes(),owner.read_bytes())
            for field in ('gold_index','tokenizer_backend_sha256','path'):
                changed=copy.deepcopy(manifest)
                if field=='tokenizer_backend_sha256':changed[field]='different_backend'
                else:
                    r=changed['records'][0]
                    if field=='path':r['audio']['path']='different_audio_path'
                    else:r[field]=2
                    r['record_sha256']=common.sha({k:v for k,v in r.items() if k!='record_sha256'})
                changed['manifest_sha256']=common.sha({k:v for k,v in changed.items() if k!='manifest_sha256'})
                with self.assertRaises(inputs.InputMismatch) as error:inputs.freeze(a,changed)
                diagnostic=error.exception.input_mismatch
                self.assertTrue(any(d['path'].endswith('/'+field) for d in diagnostic['differences']))
                self.assertEqual(inputs.read(diagnostic['actual_manifest_path']),changed)
                self.assertEqual(inputs.read(diagnostic['diagnostics_path']),diagnostic)
                self.assertEqual((a.manifest.read_bytes(),owner.read_bytes()),before)
            with patch.object(admission,'check',side_effect=error.exception),patch.object(submit.subprocess,'run') as vc,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['original','mmar','--report',str(folder/'submission.json')]),1)
            self.assertEqual(vc.call_count,0)
            self.assertIn('input_mismatch',inputs.read(folder/'submission.json'))
            with patch.object(admission,'check',side_effect=error.exception),patch.object(evaluate.subprocess,'run') as gpu,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(['original','mmar','--output-dir',str(folder/'gpu_output')]),1)
            self.assertEqual(gpu.call_count,0)
            bad_owner=dict(task='mmar',manifest_sha256='different_owner');common.write_json(owner,bad_owner)
            with self.assertRaises(inputs.InputMismatch) as mismatch:inputs.freeze(a,manifest)
            self.assertEqual(mismatch.exception.input_mismatch['kind'],'manifest_owner')
            self.assertEqual(inputs.read(owner),bad_owner);self.assertEqual(a.manifest.read_bytes(),before[0])

    def test_all_option_counts_retained_only_invalid_gt_filtered_same_cohort_both_models(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);old,rows=original_tests.FullEvaluation().fixtures(folder/'inputs','mmar')
            for i,r in enumerate(rows):
                r['choices']=(['red','blue'],['red','blue','wind'],['red','blue','wind','rain'],['red','blue','','rain'])[i%4]
                r['answer']='red';r['category']=next(g for g,n in config.MMAR_GROUPS.items() if i<sum(list(config.MMAR_GROUPS.values())[:list(config.MMAR_GROUPS).index(g)+1]))
            rows[0]['answer']='red\nblue'
            rows[4]['answer']='unknown';rows[8]['answer']=''
            common.write_json(old.metadata_json,rows);before=old.metadata_json.read_bytes()
            a=arguments.parse(['original','mmar','--metadata-json',str(old.metadata_json),
                               '--audio-root',str(old.audio_root),'--evaluation-script',str(old.evaluation_script)])
            _,mmar=__import__('samsone_stage1.dataset',fromlist=['helpers']).helpers()
            with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}):retained,audit,_=inputs.raw_records(a)
            self.assertEqual(len(retained),997);self.assertEqual(len(audit['excluded']),3)
            self.assertEqual([r['source_index'] for r in retained],[i for i in range(1000) if i not in (0,4,8)])
            self.assertEqual([r['index'] for r in retained],list(range(997)))
            self.assertEqual(audit['gold_mapping']['retained_rows'],997)
            self.assertTrue(any(len(r['choices'])==2 for r in retained))
            self.assertTrue(any(len(r['choices'])==4 and '' in r['choices'] for r in retained))
            self.assertEqual(old.metadata_json.read_bytes(),before)
            with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}):
                a.model='full_s2';second,second_audit,_=inputs.raw_records(a)
            self.assertEqual(second,retained);self.assertEqual(second_audit,audit)
            for model in config.MODELS:
                parsed=arguments.parse([model,'mmar']);cmd=submit.command(parsed,'fixture')
                self.assertEqual(arguments.forwarded(parsed),arguments.forwarded(arguments.parse(shlex.split(cmd[-1])[3:])))
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                arguments.parse(['original','mmar','--mmar-options','four'])

    def test_exclusion_audit_no_model_imports_empty_cohort_zero_vc_artifact_failures_still_block(self):
        rows=[dict(id='bad-two',question='Which?',choices=['red','blue'],answer='red\nblue'),
              dict(id='bad-four',question='Which?',choices=['red','blue','wind','rain'],answer='unknown')]
        with self.assertRaises(gold.GoldAuditError) as caught:gold.audit_rows(rows)
        self.assertEqual([r['id'] for r in caught.exception.gold_audit['excluded']],['bad-two','bad-four'])
        blank=dict(id='empty',question='Which?',choices=['red','blue'],answer='')
        _,audit=gold.audit_rows([*rows,blank,dict(blank,id='good',answer='red')])
        official=dict(status='FAIL',failures=['invalid records: scorer shape'],audio_files_resolved=4)
        self.assertTrue(inputs.source_artifacts_usable(official,[*rows,blank,dict(blank,id='good',answer='red')],audit['excluded']))
        self.assertFalse(inputs.source_artifacts_usable(dict(official,failures=['missing audio files: count=1']),rows,audit['excluded']))
        self.assertFalse(inputs.source_artifacts_usable(dict(official,audio_files_resolved=3),rows,audit['excluded']))
        broken_question=[dict(blank,id='good',answer='red',question='')]
        self.assertFalse(inputs.source_artifacts_usable(dict(official,audio_files_resolved=1),broken_question,[]))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);metadata=folder/'meta.json';common.write_json(metadata,[*rows,dict(blank,id='good',answer='red')])
            code="import sys,importlib.abc;sys.path.insert(0,"+repr(str(common.ROOT))+")\n"+\
                "class Guard(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*a):\n  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy'): raise AssertionError(name)\n"+\
                "sys.meta_path.insert(0,Guard());from samsone356m_attention_knockout.gold import main;raise SystemExit(main("+repr(['original','mmar','--metadata-json',str(metadata)])+"))"
            completed=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr)
            self.assertEqual(len(json.loads(completed.stdout)['excluded']),2)
            self.assertEqual(json.loads(completed.stdout)['retained_rows'],1)
            with patch.object(admission,'check',side_effect=caught.exception),patch.object(submit.subprocess,'run') as vc,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['original','mmar','--report',str(folder/'report.json')]),1)
            self.assertEqual(vc.call_count,0);self.assertEqual(len(inputs.read(folder/'report.json')['gold_audit']['excluded']),2)


class NativeMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_mask_direction_causal_renormalization_all_heads_and_window_boundaries(self):
        r=record();base,blocked,n=runtime.masks(67,r,'audio_to_options','cpu')
        self.assertEqual(n,200);self.assertTrue(torch.isneginf(blocked[0,0,r['option_union']][:,1:51]).all())
        self.assertTrue(torch.equal(blocked[0,0,r['readout']],base[0,0,r['readout']]))
        probs=torch.softmax(torch.randn(1,15,67,67)+blocked,dim=-1)
        self.assertEqual(float(probs[:,:,r['option_union'],1:51].abs().max()),0)
        torch.testing.assert_close(probs.sum(-1),torch.ones(1,15,67))
        _,other,count=runtime.masks(67,r,'options_to_answer','cpu');self.assertEqual(count,4)
        self.assertTrue(torch.isneginf(other[0,0,r['readout'],r['option_union']]).all())
        _,reverse,count=runtime.masks(67,r,'reverse_null','cpu');self.assertEqual(count,0);self.assertTrue(torch.equal(base,reverse))
        c=config.conditions();self.assertEqual(len(c),65);self.assertEqual(c[1]['layers'],list(range(1,6)))
        self.assertEqual(c[32]['layers'],list(range(28,33)))
        changed=dict(r,gold_index=2)
        self.assertTrue(torch.equal(runtime.masks(67,r,'options_to_answer','cpu')[1],runtime.masks(67,changed,'options_to_answer','cpu')[1]))

    def test_real32_sdpa_against_independent_eager_qkv_softmax_reference_and_restore(self):
        obj=native_tests.instance();engine=runtime.Runtime(obj);r=record()
        value=dict(prefix=torch.randn(1,67,16),mask=torch.ones(1,67,dtype=torch.long))
        before=runtime.state_digest(obj.model);plain,_=engine.forward(value,r,config.conditions()[0])
        self.assertEqual(engine.controls(value,r)['status'],'PASS')
        for condition in (config.conditions()[1],config.conditions()[17],config.conditions()[48],config.conditions()[-1]):
            reference=copy.deepcopy(engine.lm);reference.set_attn_implementation('eager')
            base,blocked,_=runtime.masks(67,r,condition['path'],'cpu');handles=[];weights=[]
            for i,layer in enumerate(reference.model.layers,1):
                def hook(_m,args,kw,index=i):
                    kw=dict(kw);kw['attention_mask']=blocked if index in condition['layers'] else base
                    return args,kw
                handles.append(layer.self_attn.register_forward_pre_hook(hook,with_kwargs=True))
                if i==condition['layers'][0]:handles.append(layer.self_attn.register_forward_hook(lambda m,args,out:weights.append(out[1].detach())))
            with torch.inference_mode():want=reference(inputs_embeds=value['prefix'],attention_mask=base,use_cache=False).logits[0,-1]
            for h in handles:h.remove()
            got,_=engine.forward(value,r,condition)
            torch.testing.assert_close(got,want,atol=1e-4,rtol=1e-4)
            w=weights[0]
            queries=r['option_union'] if condition['path']=='audio_to_options' else [r['readout']]
            keys=list(range(1,51)) if condition['path']=='audio_to_options' else r['option_union']
            self.assertEqual(float(w[:,:,queries][:,:,:,keys].abs().max()),0.)
        restored,_=engine.forward(value,r,config.conditions()[0]);self.assertTrue(torch.equal(plain,restored))
        with patch.object(engine.lm.model.layers[11].self_attn,'forward',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):engine.forward(value,r,config.conditions()[1])
        self.assertFalse(engine.active);self.assertEqual(before,runtime.state_digest(obj.model))
        self.assertTrue(all(not m._forward_pre_hooks and not m._forward_hooks for m in obj.model.modules()))

    def test_native_prefix_capture_actual_tokenizer_mock_encoder_and_single_audio_call(self):
        tokenizer,mapping,normalize=tokens();obj=native_tests.instance();engine=runtime.Runtime(obj)
        # Tiny public fixture's tokenizer is intentionally synthetic; match its exact prompt IDs.
        with tempfile.TemporaryDirectory() as temp:
            import soundfile as sf
            path=Path(temp)/'audio.wav';sf.write(path,np.sin(np.arange(1600)/17),8000)
            prompt='which sound? a) red b) blue '+config.INSTRUCTION
            normalized=normalize(prompt)+' answer: '
            ids=obj._tokenize(normalized)['input_ids'][0].tolist()
            r=dict(record(),prompt=prompt,prompt_normalized=normalized,prompt_ids=ids,readout=52+len(ids)-1,
                   audio={'path':str(path)})
            with patch.object(common,'file_sha',side_effect=AssertionError('prefix must not hash audio')):
                value=engine.prefix(r)
            self.assertEqual(value['prefix'].shape,(1,r['readout']+1,16));self.assertNotIn('generate',engine.lm.__dict__)

    def test_native_logit_differences_top1_and_numeric_controls_never_gate_formal_inference(self):
        obj=native_tests.instance();engine=runtime.Runtime(obj);r=record()
        value=dict(prefix=torch.randn(1,67,16),mask=torch.ones(1,67,dtype=torch.long))
        native_forward=engine.lm.forward;explicit_forward=engine.forward
        baseline,_=explicit_forward(value,r,config.conditions()[0])
        def shifted_native(*args,**kwargs):
            result=native_forward(*args,**kwargs)
            result.logits=result.logits+.04169142246246338
            winner=(int(baseline.argmax())+1)%len(baseline)
            result.logits[0,-1,winner]=baseline.max()+10
            return result
        def shifted_null(v,record,c,observe=True):
            logits,audit=explicit_forward(v,record,c,observe)
            return (logits+.01 if c['path']=='reverse_null' else logits),audit
        with patch.object(engine.lm,'forward',side_effect=shifted_native),patch.object(engine,'forward',side_effect=shifted_null):
            diagnostics=engine.controls(value,r)
        self.assertEqual(diagnostics['status'],'PASS')
        self.assertGreater(diagnostics['native_max_abs_error'],.04)
        self.assertFalse(diagnostics['native_top1_equal']);self.assertFalse(diagnostics['reverse_null_exact'])
        self.assertEqual(diagnostics['numeric_control_policy'],'diagnostic_only_no_thresholds')
        for condition in (config.conditions()[0],config.conditions()[1],config.conditions()[-1]):
            logits,_=engine.forward(value,r,condition);metrics.decision(logits,r)
        with patch.object(engine.lm,'forward',side_effect=RuntimeError('diagnostic reference unavailable')):
            self.assertEqual(engine.controls(value,r)['native_reference_status'],'ERROR_RECORDED')
        self.assertFalse(engine.active)

    def test_real_schema1_full_restore_and_original_fp32_no_parameter_changes(self):
        from samsone356m_s2_full_finetune.model import TrainingModel
        obj=native_tests.instance();wrapped=TrainingModel(obj.model)
        with torch.no_grad():
            for p in wrapped.parameters():
                if p.requires_grad:p.add_(.01)
        payload=s2_tests.actual_payload(wrapped,'full')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'full.ckpt';torch.save(payload,path)
            a=arguments.parse(['full_s2','mmar','--checkpoint',str(path)])
            from samsone356m_eval import runtime as native
            def released(*args,**kw):return native_tests.instance(),dict(original_tests.MODEL,checkpoint_sha256='initial356')
            with patch.object(native,'construct',side_effect=released):engine,audit=runtime.construct(a)
            self.assertEqual(audit['state_sha256'],runtime.state_digest(engine.instance.model))
            self.assertTrue(all(torch.equal(v,engine.instance.model.state_dict()[n]) for n,v in obj.model.state_dict().items()))
            payload['route']='wrong';torch.save(payload,path)
            with patch.object(native,'construct',side_effect=released),self.assertRaises(ValueError):runtime.construct(a)

    def test_real960_dimension15query5kv_independent_qkv_rope_softmax(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
        lm=LlamaForCausalLM(LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=1,
              num_attention_heads=15,num_key_value_heads=5,vocab_size=32,attention_dropout=0.)).float().eval()
        lm.set_attn_implementation('sdpa');attn=lm.model.layers[0].self_attn
        x=torch.randn(1,67,960);r=record();base,mask,_=runtime.masks(67,r,'audio_to_options','cpu')
        positions=torch.arange(67)[None,:]
        with torch.inference_mode():
            cosine,sine=lm.model.rotary_emb(x,positions)
            actual,_=attn(x,position_embeddings=(cosine,sine),attention_mask=mask)
            q=attn.q_proj(x).view(1,67,15,64).transpose(1,2)
            k=attn.k_proj(x).view(1,67,5,64).transpose(1,2)
            v=attn.v_proj(x).view(1,67,5,64).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,cosine,sine)
            weights=(q@repeat_kv(k,3).transpose(-2,-1)/8+mask).softmax(-1)
            expected=attn.o_proj((weights@repeat_kv(v,3)).transpose(1,2).reshape(1,67,960))
        torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
        self.assertEqual(float(weights[:,:,r['option_union'],1:51].abs().max()),0.)


class NumericAndExecution(unittest.TestCase):
    def test_hand_computed_normalization_empty_slot_margin_sign_and_paired_bootstrap(self):
        r=record();d=metrics.decision(np.array([0.,2.,0.,-2.]),r)
        self.assertAlmostEqual(d['gold_probability'],np.exp(2)/(np.exp(2)+1));self.assertIsNone(d['probabilities'][1])
        metrics.validate(d,r)
        ci=metrics.bootstrap(np.tile([[-25.,10.]],(8,1)),64)
        self.assertEqual(ci['low'],[-25.,10.]);self.assertEqual(ci['high'],[-25.,10.])
        cluster=metrics.bootstrap(np.tile([[-25.,10.]],(8,1)),64,clusters=['same']*8)
        self.assertEqual(cluster['low'],[-25.,10.])
        self.assertEqual(cluster['unit'],'audio_path_clusters')

    def test_eight_actual_worker_startup_processes_both_models_resume_partial_and_pair_plots(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);fixtures=[process_fixture(folder,model=m) for m in config.MODELS]
            script=ROOT/'tests/samsone356m_attention_knockout_fixture.py'
            for a,argv,manifest,binding,model,payload in fixtures:
                # One worker stops after 13 durable conditions; other ranks complete.
                for repeat in (0,1,2):
                    children=[]
                    for rank in range(config.WORLD):
                        log=(folder/f'{a.model}-{repeat}-{rank}.log').open('w',encoding='utf-8')
                        child=subprocess.Popen([sys.executable,'-I','-B',str(script),str(payload),str(rank),str(13 if repeat==0 and rank==0 else 0)],stdout=log,stderr=subprocess.STDOUT)
                        children.append((child,log))
                    for rank,(child,log) in enumerate(children):
                        code=child.wait(timeout=120);log.close()
                        self.assertEqual(code,1 if repeat==0 and rank==0 else 0,(folder/f'{a.model}-{repeat}-{rank}.log').read_text()[-5000:])
                    if repeat==0:
                        with (a.output_dir/'ranks/rank00/samples.jsonl').open('ab') as stream:stream.write(b'{"partial":')
                    if repeat==2:
                        self.assertTrue(all(inputs.read(a.output_dir/'ranks'/f'rank{r:02d}'/'fixture_calls.json')['calls']==0 for r in range(config.WORLD)))
                binding,frozen,decisions,uuids=results.collect(a.output_dir)
                self.assertEqual(len(decisions),12);self.assertEqual(len(decisions[0]),65)
                self.assertEqual(len(uuids),8)
                assigned=[]
                for rank in range(8):
                    indices=inputs.read(a.output_dir/'ranks'/f'rank{rank:02d}'/'worker_report.json')['indices']
                    self.assertEqual(indices,list(range(rank,12,8)));assigned.extend(indices)
                self.assertEqual(sorted(assigned),list(range(12)))
                common.write_json(a.output_dir/'raw_complete.json',dict(status='PASS',experiment_sha256=common.sha(binding),
                                  rows=len(frozen['records']),conditions=len(binding['conditions']),gpu_uuids=uuids))
                summary=analyze.analyze(a);self.assertEqual(summary['status'],'PASS')
                self.assertTrue(all(c['mean_delta_pp']<0 for c in summary['conditions']))
                self.assertEqual(summary['cluster_unit'],'canonical_audio_path')
                self.assertEqual(summary['cluster_bootstrap']['unit'],'audio_path_clusters')
                row_map=inputs.read(a.output_dir/f'analysis_b{a.bootstrap_repeats}_seed1234/row_map.json')
                self.assertTrue(all('audio_path' in r and 'audio_sha256' not in r for r in row_map))
            report=compare.compare(fixtures[0][0]);self.assertEqual(report['status'],'PASS',report)
            svg=next(f for f in report['plots']['files'] if f.endswith('mmar_attention_knockout_k9.svg'))
            self.assertIn('valid GT-to-option mapping; N=12',Path(svg).read_text(encoding='utf-8'))
            wrong=copy.copy(fixtures[0][0]);wrong.window_width=1
            with self.assertRaisesRegex(ValueError,'analysis request'):analyze.analyze(wrong)
            with self.assertRaisesRegex(ValueError,'analysis request'):compare.compare(wrong)
            saved=inputs.read(Path(report['directory'])/'comparison.json')
            self.assertTrue(all(c['mean_delta_pp']<0 for c in saved['training_effect']['conditions']))
            self.assertEqual(len(report['plots']['files']),6)
            demo=ROOT/'.cache/samsone356m_attention_knockout_validation';demo.mkdir(parents=True,exist_ok=True)
            import shutil
            for file in report['plots']['files']:shutil.copyfile(file,demo/Path(file).name)
            # Fresh CPU-only analysis must not import any model/audio dependency.
            code="import sys,importlib.abc;sys.path[:0]="+repr([str(common.ROOT),str(ROOT/'.codex_audio_cutoff_deps')])+"\n"+\
                 "class Guard(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*a):\n  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'): raise AssertionError(name)\n"+\
                 "sys.meta_path.insert(0,Guard());from samsone356m_attention_knockout.analyze import main;raise SystemExit(main("+repr(fixtures[0][1])+"))"
            fresh=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True)
            self.assertEqual(fresh.returncode,0,fresh.stderr)

    def test_submission_four_exact_bindings_cpu_failure_zero_vc_and_ready_once(self):
        for model in config.MODELS:
            for task in config.TASKS:
                a=arguments.parse([model,task]);cmd=submit.command(a,'fixture')
                self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','8','64','256G','1'])
                self.assertIn('--nproc-per-node=8',evaluate.launch(a))
                self.assertEqual(arguments.forwarded(a),arguments.forwarded(arguments.parse(shlex.split(cmd[-1])[3:])))
        for status,preflight in (('READY_FOR_GPU',False),('FAILED',False),('READY_FOR_GPU',True)):
            with tempfile.TemporaryDirectory() as temp:
                with patch.object(admission,'check',return_value=({'status':status},{'records':[1,2]})),\
                     patch.object(submit.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='fixture',stderr='')) as vc,contextlib.redirect_stdout(io.StringIO()):
                    code=submit.main(['original','mmar','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if preflight else [])])
                self.assertEqual(vc.call_count,1 if status=='READY_FOR_GPU' and not preflight else 0)
                self.assertEqual(code,int(status=='FAILED'))

    def test_journal_corrupt_complete_row_progress_and_identity_refused_analysis_read_only(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a,argv,manifest,binding,model,payload=process_fixture(folder)
            from samsone356m_attention_knockout_fixture import Engine
            engine=Engine(0,'original');record=manifest['records'][0];condition=config.conditions()[0]
            rank=a.output_dir/'ranks/rank00'
            with storage.output_lock(rank):
                storage.claim_output(rank,{'fixture':'owned'})
                journal=storage.Journal(rank,manifest['records'],config.conditions(),0)
                logits,audit=engine.forward(record,record,condition);journal.append(record,condition,metrics.decision(logits,record),audit)
            before=journal.path.read_bytes()
            journal.progress.write_bytes(b'{"wrong":true}\n')
            with self.assertRaises(ValueError):storage.Journal(rank,manifest['records'],config.conditions(),0)
            self.assertEqual(before,journal.path.read_bytes())
            journal.path.write_bytes(before+b'{')
            with self.assertRaises(ValueError):storage.read_complete(journal.path,manifest['records'],config.conditions(),0)
            self.assertEqual(journal.path.read_bytes(),before+b'{')
            with self.assertRaises(ValueError):storage.claim_output(rank,{'fixture':'different'})

    def test_reasonaqa_two_model_compare_plot_and_true_identity_mismatch_before_forward(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);script=ROOT/'tests/samsone356m_attention_knockout_fixture.py'
            fixtures=[process_fixture(folder,model=m,task='reasonaqa_mcq',rows=8) for m in config.MODELS]
            for a,argv,manifest,binding,model,payload in fixtures:
                children=[subprocess.Popen([sys.executable,'-I','-B',str(script),str(payload),str(rank),'0'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for rank in range(config.WORLD)]
                for child in children:
                    stdout,stderr=child.communicate(timeout=120);self.assertEqual(child.returncode,0,stdout+stderr)
                bound,frozen,_,uuids=results.collect(a.output_dir)
                common.write_json(a.output_dir/'raw_complete.json',dict(status='PASS',experiment_sha256=common.sha(bound),
                                  rows=len(frozen['records']),conditions=len(bound['conditions']),gpu_uuids=uuids))
            report=compare.compare(fixtures[0][0]);self.assertEqual(report['status'],'PASS')
            import shutil
            demo=ROOT/'.cache/samsone356m_attention_knockout_validation';demo.mkdir(exist_ok=True)
            for file in report['plots']['files']:shutil.copyfile(file,demo/Path(file).name)
            a,argv,manifest,binding,model,payload=process_fixture(folder/'mismatch')
            body=inputs.read(payload);body['mismatch']=True;common.write_json(payload,body)
            completed=subprocess.run([sys.executable,'-I','-B',str(script),str(payload),'0','0'],capture_output=True,text=True)
            self.assertEqual(completed.returncode,1,completed.stdout+completed.stderr)
            report=inputs.read(a.output_dir/'ranks/rank00/worker_report.json')
            self.assertEqual(report['identity_mismatches'][0]['path'],'/checkpoint_sha256')
            self.assertEqual(inputs.read(a.output_dir/'ranks/rank00/fixture_calls.json')['calls'],0)

    def test_coordinator_launch_masks_cuda_and_wrong_owned_output_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a,argv,manifest,binding,model,payload=process_fixture(folder)
            ready=dict(status='READY_FOR_GPU',binding=binding,model_audit=model)
            def check(_a):
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'');return ready,manifest
            def launch(cmd,**kwargs):
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'7,6,5,4,3,2,1,0')
                self.assertEqual(cmd,evaluate.launch(a));return types.SimpleNamespace(returncode=7)
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'7,6,5,4,3,2,1,0'}),patch.object(admission,'check',side_effect=check),\
                 patch.object(evaluate.subprocess,'run',side_effect=launch) as called,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(argv),1);before=(a.output_dir/'experiment_report.json').read_bytes()
                ready['binding']=dict(binding,checkpoint_sha256='wrong')
                self.assertEqual(evaluate.main(argv),1)
                self.assertEqual(called.call_count,1);self.assertEqual(before,(a.output_dir/'experiment_report.json').read_bytes())

    def test_real_bash_four_previews_no_models_and_space_paths(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            guard=folder/'guard';guard.mkdir()
            (guard/'sitecustomize.py').write_text("import sys,importlib.abc\nclass Guard(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*a):\n  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'): raise AssertionError(name)\nsys.meta_path.insert(0,Guard())\n")
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join([str(guard),*sys.path]),'MSYS_NO_PATHCONV':'1'}
            for model in config.MODELS:
                for task in config.TASKS:
                    for entry in ('run_samsone356m_attention_knockout_8gpu_3090.sh','run_samsone356m_attention_knockout_4gpu_3090.sh'):
                        run=subprocess.run([str(bash),str(common.ROOT/entry),model,task,'--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
                        self.assertEqual(run.returncode,0,run.stderr)
                        preview=json.loads(run.stdout)
                        self.assertIn('space root',preview['arguments']['output_dir'])
                        self.assertEqual(preview['vc_args'][preview['vc_args'].index('-g')+1],'8')

    def test_eight_device_binding_execution_identity_and_old_shards_refused(self):
        devices=['GPU-'+str(i) for i in (7,3,5,1,6,2,4,0)]
        env=dict(RANK='0',LOCAL_RANK='0',WORLD_SIZE='8',LOCAL_WORLD_SIZE='8',CUDA_VISIBLE_DEVICES=','.join(devices))
        for rank in range(8):
            self.assertEqual(worker.device_binding(dict(env,RANK=str(rank),LOCAL_RANK=str(rank))),(rank,devices[rank]))
        for changed in (dict(WORLD_SIZE='4'),dict(LOCAL_WORLD_SIZE='4'),dict(LOCAL_RANK='1'),
                        dict(CUDA_VISIBLE_DEVICES='0,1,2,3'),dict(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,6')):
            with self.assertRaises(ValueError):worker.device_binding(dict(env,**changed))
        with tempfile.TemporaryDirectory() as temp:
            a,_,_,binding,_,_=process_fixture(Path(temp))
            self.assertEqual(binding['workers'],8)
            self.assertIn('v6_8gpu_no_audio_hash',arguments.parse(['original','mmar']).output_root.name)
            old=dict(binding,workers=4)
            with self.assertRaises(admission.IdentityMismatch):admission.verify_identity(old,binding)
            common.write_json(a.output_dir/'run_config.json',old)
            with self.assertRaisesRegex(ValueError,'root input/protocol'):results.collect(a.output_dir)

    def test_parent_sources_unchanged(self):
        import hashlib
        for name,sha in inputs.read(config.PACKAGE/'parent_sources.json')['files'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha,name)
