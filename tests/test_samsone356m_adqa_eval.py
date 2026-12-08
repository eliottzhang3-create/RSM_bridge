"""ADQA3000 admission/parser/resume plus real three-backend native generation."""
import contextlib
import copy
import csv
import hashlib
import importlib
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
import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone_eval import storage
from samsone356m_adqa_eval import arguments, benchmark, data, preflight, registry, runtime, scoring, submit
import test_samsone356m_eval as native_tests
import test_samsone356m_suffix_kv_eval as suffix_tests
import test_samsone_eval as old_tests

ROOT = Path(__file__).resolve().parents[1]
KEYS = tuple(registry.MODELS)


def fixture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'eval_audios').mkdir(exist_ok=True)
    import wave
    p = folder/'eval_audios/source.wav'
    with wave.open(str(p), 'wb') as stream:
        stream.setparams((2, 2, 8000, 0, 'NONE', 'not compressed'))
        stream.writeframes(b'\x01\x00\x02\x00'*1600)
    records = [dict(id=f'eval_{3000-i:04}', audio_path='eval_audios/source.wav',
        question_text=f'question {i}?', answer='blue', multi_choice=['red','blue','wind','rain','beep'][:2+i%4],
        extra={'retained':i}) for i in range(3000)]
    (folder/'eval.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    return records


def args_for(key, folder):
    return arguments.parse(['--model', key, '--dataset-dir', str(folder), '--output-dir', str(folder.parent/(folder.name+'_'+key+'_out'))])


def raw_generation(prompt):
    index = int(prompt.split('question ')[1].split('?')[0])
    text = ('b) blue','BLUE','B','a) blue','')[index%5]
    return dict(generated_text=text, generated_token_ids=[3,0], prompt_token_ids=[7,8],
        prefix={'shape':[1,60,16], 'sha256':'synthetic_shared_audio_text_prefix'}, stop_reason='eos_token')


def rows_for(catalog):
    result=[]
    for sample in catalog:
        row=dict(row_index=sample['row_index'],sample=sample,generation=raw_generation(sample['prompt']))
        row['record_sha256']=common.sha(row);result.append(row)
    return result


def full_payload(obj):
    module='samsone356m_s2_full_finetune'
    m=importlib.import_module(module+'.model');c=importlib.import_module(module+'.contract')
    cp=importlib.import_module(module+'.checkpoint');pre=importlib.import_module(module+'.preflight')
    wrapped=m.TrainingModel(obj.model).eval()
    # Make trained projector and LM different from released initialization.
    with torch.no_grad():
        for n,p in wrapped.named_parameters():
            if m.trainable_name(n):p.add_(torch.randn_like(p)*.002)
    contract=dict(recipe=copy.deepcopy(c.RECIPE),geometry=c.geometry(272824),
        code='historical_code_metadata_only',dataset_seal='not_read',initialization={'sha256':'original'})
    optimizer=pre.build_optimizer(wrapped,contract['geometry'])
    return cp.payload(wrapped,optimizer,contract,12789,[],m.frozen_digest(wrapped))


def native_public(key):
    if key=='delta_reentry_sigmoid0':
        obj=suffix_tests.public_bundle(key)
    else:
        from transformers import LlamaForCausalLM
        obj=native_tests.instance()
        cfg=copy.deepcopy(obj.model.text_model.model.config);cfg.vocab_size=34111
        obj.model.text_model.model=LlamaForCausalLM(cfg).float().eval().requires_grad_(False)
        obj.model.text_model.embedding_layer=obj.model.text_model.model.get_input_embeddings()
        tokenizer,reverse,_=suffix_tests.real_tokens();tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
        obj.model.text_model.tokenizer=tokenizer
        obj.model.text_model.tokens_map={v:k for k,v in reverse.items()}
        obj._original_to_pruned_token_id=reverse
        if key=='full':
            wrapped=importlib.import_module('samsone356m_s2_full_finetune.model').TrainingModel(obj.model).eval()
            with torch.no_grad():
                obj.model.text_model.model.model.layers[20].mlp.down_proj.weight.add_(.002)
            obj._s2_eval_model='full'
            obj.model.text_model.model.config.use_cache=True
            obj.model.text_model.model.generation_config.use_cache=True
        obj.model.eval().requires_grad_(False)
    obj._adqa_eval_model=key
    return obj


class DataTests(unittest.TestCase):
    def test_real_empty_slot_keeps_original_prompt_and_gold_numbering(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';records=fixture(folder);a=args_for('original',folder)
            records[370].update(question_text='In the video skit, after the man knocked on the door, did he go inside?',
                answer='Entered',multi_choice=['','Entered','Did not enter'])
            a.metadata_json.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):got,audit,catalog=data.prepare(a)
            self.assertEqual(got,records)
            self.assertEqual(catalog[370]['choices'],['','Entered','Did not enter'])
            self.assertEqual(catalog[370]['prompt'],records[370]['question_text']+' a)  b) Entered c) Did not enter')
            self.assertEqual(audit['empty_choice_audit'],[dict(row_index=370,id=records[370]['id'],choice_indices=[0])])
            self.assertEqual(scoring.parse('b)',catalog[370]['choices'])['choice_index'],1)

    def test_full_metadata_and_audio_error_lists_block_all_vc_submissions(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';records=fixture(folder);a=args_for('original',folder)
            lines=[json.dumps(r)+'\n' for r in records]
            lines[16]='{bad json}\n'
            lines[370]=json.dumps({**records[370],'answer':'unknown'})+'\n'
            lines[1000]=json.dumps({**records[1000],'id':records[0]['id']})+'\n'
            a.metadata_json.write_text(''.join(lines),encoding='utf-8')
            with self.assertRaises(data.AdmissionError) as error:data.load(a)
            self.assertEqual([e['line'] for e in error.exception.errors],[17,371,1001])
            self.assertEqual(error.exception.phase,'metadata')
            records[16]['audio_path']='eval_audios/missing17.wav'
            records[370]['audio_path']='eval_audios/missing371.wav'
            a.metadata_json.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            report_path=Path(temp)/'submission.json'
            with patch.object(preflight,'check') as check,patch.object(submit.subprocess,'run') as vc,contextlib.redirect_stdout(io.StringIO()):
                code=submit.main(['all','--dataset-dir',str(folder),'--report',str(report_path)])
            report=json.loads(report_path.read_text())
            self.assertEqual(code,1);self.assertFalse(check.called);self.assertFalse(vc.called)
            self.assertEqual(report['admission_phase'],'audio')
            self.assertEqual([e['line'] for e in report['admission_errors']],[17,371])
            self.assertTrue(all(not j['vc_attempted'] for j in report['jobs']))

    def test_public_line17_duplicate_distractors_and_duplicate_gold_are_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';records=fixture(folder);a=args_for('original',folder)
            records[16].update(question_text='At the end of the word, what kind of stop release do you perceive?',
                answer='Fully released',multi_choice=['None','None','Unreleased stop','Fully released'])
            records[0].update(answer='blue',multi_choice=['blue',' BLUE ','wind'])
            a.metadata_json.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):loaded,audit,catalog=data.prepare(a)
            self.assertEqual(loaded,records);self.assertEqual(len(catalog),3000)
            self.assertEqual(catalog[16]['choices'],['None','None','Unreleased stop','Fully released'])
            self.assertEqual(catalog[16]['prompt'],records[16]['question_text']+' a) None b) None c) Unreleased stop d) Fully released')
            self.assertEqual(audit['duplicate_choice_rows'],2)
            self.assertEqual(audit['duplicate_choice_audit'][1]['row_index'],16)
            self.assertEqual(audit['duplicate_choice_audit'][1]['groups'][0]['choice_indices'],[0,1])

    def test_mount_alias_different_roots_preserve_logical_content_catalog(self):
        import shutil
        with tempfile.TemporaryDirectory() as temp:
            left=Path(temp)/'mount_a';right=Path(temp)/'mount_b';fixture(left)
            shutil.copytree(left,right)
            with contextlib.redirect_stdout(io.StringIO()):
                _,a,ca=data.prepare(args_for('original',left))
                _,b,cb=data.prepare(args_for('original',right))
            self.assertEqual(ca,cb);self.assertEqual(a['catalog_sha256'],b['catalog_sha256'])
            self.assertNotEqual(data.audio_path(args_for('original',left),ca[0]['official_record']),
                                data.audio_path(args_for('original',right),cb[0]['official_record']))

    def test_complete3000_jsonl_order_2to5_choices_audio_paths_and_content(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';records=fixture(folder);a=args_for('original',folder)
            with contextlib.redirect_stdout(io.StringIO()):got,audit,catalog=data.prepare(a)
            self.assertEqual(records,got);self.assertEqual(len(catalog),3000)
            self.assertEqual(catalog[0]['id'],'eval_3000');self.assertEqual(catalog[-1]['id'],'eval_0001')
            self.assertEqual(audit['choice_count_histogram'],{'2':750,'3':750,'4':750,'5':750})
            self.assertFalse(audit['audio_decoded']);self.assertEqual(audit['catalog_sha256'],common.sha(catalog))
            self.assertEqual(catalog[3]['prompt'],'question 3? a) red b) blue c) wind d) rain e) beep')
            self.assertEqual(catalog[0]['audio_path'],'eval_audios/source.wav')
            self.assertEqual(catalog[0]['official_record']['extra'],{'retained':0})

    def test_malformed_missing_duplicate_labels_choices_gold_and_count_rejected(self):
        base=dict(id='eval_0001',audio_path='eval_audios/a.wav',question_text='what?',answer='blue',multi_choice=['red','blue'])
        for change in ({'id':1},{'answer':'missing'},{'multi_choice':['one']},
                       {'multi_choice':['red','']},{'question_text':''},{'audio_path':'../outside.wav'},
                       {'audio_path':'/absolute.wav'},{'audio_path':'C:\\a.wav'}):
            with self.assertRaises(ValueError):data.validate_record({**base,**change})
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a=args_for('original',folder)
            for text in (json.dumps(base)+'\n',json.dumps(base)+'\n'+json.dumps(base)+'\n','\n','{bad}\n'):
                a.metadata_json.write_text(text)
                with self.assertRaises(ValueError):data.load(a)

    def test_audio_missing_empty_symlink_escape_and_metadata_change_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';records=fixture(folder);a=args_for('original',folder)
            path=folder/'eval_audios/source.wav'
            self.assertEqual(data.audio_path(a,records[0]),path.resolve())
            path.write_bytes(b'')
            with self.assertRaises(ValueError):data.audio_path(a,records[0])
            with self.assertRaises(ValueError):data.audio_path(a,{**records[0],'audio_path':'missing.wav'})
            outside=Path(temp)/'outside.wav';outside.write_bytes(b'not_inside')
            # Resolve check covers symlink escapes independently of OS ability to create links.
            with patch.object(Path,'resolve',side_effect=[folder.absolute(),outside.absolute()]):
                with self.assertRaises(ValueError):data.audio_path(a,records[0])
            with patch.object(common,'file_sha',side_effect=['before','after']):
                with self.assertRaisesRegex(ValueError,'changed'):data.load(a)


class ScoringTests(unittest.TestCase):
    def test_exact_text_standalone_label_matching_label_text_and_five_options(self):
        choices=['Rain','Wind','Bird song','A beep','Jazz music']
        for text,index in [(' rain ',0),('WIND',1),('bird\t song',2),('a)',0),('(B)',1),('C.',2),('d',3),
                           ('E) Jazz music',4),('(c) bird song',2),('B. Wind',1)]:
            result=scoring.parse(text,choices)
            self.assertEqual(result['status'],'RESOLVED',(text,result));self.assertEqual(result['choice_index'],index)
            self.assertEqual(result['answer'],choices[index])

    def test_conflict_multiple_unknown_empty_punctuation_and_explanations_invalid(self):
        choices=['red','blue','wind']
        for text in ('','a) blue','b) red','d)','red or blue','blue because I hear water','blue.','answer: blue','B) blue\nA) red'):
            result=scoring.parse(text,choices);self.assertEqual(result['status'],'INVALID',(text,result))
        self.assertEqual(scoring.parse('a',['red','a'])['choice_index'],1)
        self.assertEqual(scoring.parse('a',['a','red'])['choice_index'],0)

    def test_real_musical_notes_exact_body_priority_and_explicit_labels(self):
        choices=['G','D','E','A#']
        for text,index in [('D',1),('d',1),('G',0),('d)',3),('b) D',1),('a) G',0)]:
            self.assertEqual(scoring.parse(text,choices)['choice_index'],index,text)
        self.assertEqual(scoring.parse('G',['Em','C','F#m','G'])['choice_index'],3)
        self.assertEqual(scoring.parse('d) D',choices)['reason'],'label_text_conflict')

    def test_empty_slot_answers_do_not_crash_or_shift_labels(self):
        choices=['','Entered','Did not enter']
        for text in ('','a','a)','(A)','a) Entered'):
            self.assertEqual(scoring.parse(text,choices)['status'],'INVALID',text)
        for text in ('Entered','B','b) Entered'):
            self.assertEqual(scoring.parse(text,choices)['choice_index'],1,text)
        self.assertEqual(scoring.parse('c)',choices)['choice_index'],2)

    def test_native_alias_restores_original_text_without_guessing_or_collisions(self):
        choices=['vowel (/a\u028a/)','vile (/a\u026a/)','vote (/o\u028a/)','vein (/e\u026a/)']
        for text in ('vowel (/a/)','a) vowel (/a/)'):
            result=scoring.parse(text,choices)
            self.assertEqual(result['answer'],choices[0]);self.assertEqual(result['choice_index'],0)
        choices=['I\u2019ve been to London.','Another answer']
        self.assertEqual(scoring.parse('ive been to london.',choices)['answer'],choices[0])
        self.assertEqual(scoring.parse('I\u2019ve been to London.',choices)['method'],'exact_text')
        self.assertEqual(scoring.parse('ive been to london. \u2603',choices)['status'],'INVALID')
        self.assertEqual(scoring.parse('blue\u2603',['blue','red'])['status'],'INVALID')
        collision=['hat (/\u00e6/)','hat (/\u026a/)']
        self.assertEqual(scoring.parse('hat (//)',collision)['reason'],'ambiguous_native_choice_alias')
        self.assertEqual(scoring.parse('a) hat (//)',collision)['reason'],'ambiguous_native_choice_alias')
        self.assertEqual(scoring.parse('hat (/\u00e6/)',collision)['choice_index'],0)
        self.assertEqual(scoring.parse('b)',collision)['choice_index'],1)
        duplicate=['I\u2019ve','I\u2019VE','other']
        self.assertEqual(scoring.parse('ive',duplicate)['choice_indices'],[0,1])
        self.assertIsNone(scoring.parse('ive',duplicate)['choice_index'])

    def test_parser_is_gold_blind_and_literal_options_with_label_punctuation(self):
        import inspect
        self.assertEqual(tuple(inspect.signature(scoring.parse).parameters),('text','choices'))
        self.assertEqual(scoring.parse('a.m.',['a.m.','p.m.'])['choice_index'],0)
        self.assertEqual(scoring.parse('B) word',['B) word','other'])['choice_index'],0)
        self.assertEqual(scoring.parse('SAME',['same','SAME'])['choice_indices'],[0,1])
        for choices in ([''],['x']*6):
            with self.assertRaises(ValueError):scoring.parse('x',choices)

    def test_duplicate_text_and_labels_resolve_content_without_first_index_bias(self):
        choices=['None','None','Unreleased stop','Fully released']
        for text,good,indices in [('None',False,[0,1]),('a)',False,[0,1]),('b) None',False,[0,1]),
                                  ('c) Unreleased stop',False,[2]),('D',True,[3]),('Fully released',True,[3])]:
            result=scoring.parse(text,choices)
            self.assertEqual(result['status'],'RESOLVED')
            self.assertEqual(result['choice_indices'],indices)
            self.assertEqual(data.normalized(result['answer'])=='fully released',good)
        repeated_gold=['blue',' BLUE ','wind']
        for text in ('blue','a)','b)','a) BLUE','b) blue'):
            result=scoring.parse(text,repeated_gold)
            self.assertEqual(result['status'],'RESOLVED',(text,result))
            self.assertEqual(result['choice_indices'],[0,1])
            self.assertEqual(data.normalized(result['answer']),'blue')
        self.assertIsNone(scoring.parse('blue',repeated_gold)['choice_index'])
        self.assertEqual(scoring.parse('b)',repeated_gold)['choice_index'],1)
        self.assertEqual(scoring.parse('c) blue',repeated_gold)['reason'],'label_text_conflict')
        self.assertEqual(scoring.parse('blue or wind',repeated_gold)['status'],'INVALID')

    def test_full3000_denominator_prediction_csv_and_wrong_order_checksum_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'data';fixture(folder);a=args_for('original',folder)
            with contextlib.redirect_stdout(io.StringIO()):_,_,catalog=data.prepare(a)
            rows=rows_for(catalog);out=Path(temp)/'score';out.mkdir()
            report=scoring.run(out,catalog,rows)
            self.assertEqual(report['correct'],1800);self.assertEqual(report['total'],3000)
            self.assertEqual(report['accuracy_percent'],60.);self.assertEqual(report['invalid'],1200);self.assertEqual(report['empty'],600)
            self.assertFalse(report['csv_submission_ready']);self.assertFalse(report['official_script'])
            exported=list(csv.DictReader((out/'predictions.csv').open(encoding='utf-8',newline='')))
            self.assertEqual(len(exported),3000);self.assertEqual(exported[0],{'question':'eval_3000','answer':'blue'})
            self.assertEqual(exported[3]['answer'],'')
            for broken in (rows[:-1],[rows[1],rows[0],*rows[2:]]):
                with self.assertRaises(ValueError):scoring.evaluate(catalog,broken)
            rows[0]['generation']['generated_text']='red'
            with self.assertRaises(ValueError):scoring.evaluate(catalog,rows)


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_text_admission_collects_every_bad_row(self):
        from samsone.inference.models import Samsone356M
        tokenizer,reverse,_=suffix_tests.real_tokens();tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
        obj=Samsone356M.__new__(Samsone356M);obj.device=torch.device('cpu')
        obj._original_to_pruned_token_id=reverse
        obj.model=types.SimpleNamespace(text_model=types.SimpleNamespace(tokenizer=tokenizer,
            model=types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=8192))))
        catalog=[dict(id=f'bad{i}',row_index=i,prompt=tokenizer.eos_token+' a) red b) blue') for i in range(2)]
        with self.assertRaises(data.AdmissionError) as error:
            runtime.audit_inputs(obj,types.SimpleNamespace(model='original'),catalog)
        self.assertEqual(error.exception.phase,'native_text')
        self.assertEqual([r['line'] for r in error.exception.errors],[1,2])

    def test_three_exact_backend_dispatch_released_fp32_and_strict_schema1_6_loads(self):
        for key in KEYS:
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'checkpoint.ckpt'
                if key=='delta_reentry_sigmoid0':
                    wrapped,_=suffix_tests.bundle(key);saved=suffix_tests.payload(key,wrapped)
                elif key=='full':
                    saved=full_payload(native_tests.instance())
                else:
                    original=native_tests.instance().model.bfloat16()
                    saved={'state_dict':{'audio_lm.'+n:v.clone() for n,v in original.state_dict().items()}}
                torch.save(saved,p)
                a=arguments.parse(['--model',key,'--checkpoint',str(p)])
                def initial(_args,device='cpu',dtype='float32'):
                    obj=native_tests.instance()
                    if key=='original':
                        from samsone356m_eval.model import load_checkpoint
                        load_checkpoint(obj.model,p)
                    return obj,dict(old_tests.MODEL,checkpoint_sha256=common.file_sha(p) if key=='original' else 'original')
                patch_target='samsone356m_eval.runtime.model.construct' if key=='original' else registry.MODELS[key]['backend']+'.native.construct'
                with patch(patch_target,side_effect=initial),contextlib.redirect_stdout(io.StringIO()):
                    obj,audit=runtime.construct(a)
                self.assertEqual(obj._adqa_eval_model,key);self.assertEqual(audit['adqa_target']['logical_layers'],54 if key==KEYS[0] else 32)
                self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in obj.model.parameters()))
                self.assertTrue(all(not m.training for m in obj.model.modules()))
                if key!='original':
                    self.assertEqual(audit['s2_restore']['step'],registry.MODELS[key]['step'])
                    self.assertFalse(audit['s2_restore']['optimizer_restored'])
                expected=saved['state_dict']
                self.assertTrue(all(torch.equal(v,expected['audio_lm.'+n].float()) for n,v in obj.model.state_dict().items()))
                self.assertIs(obj.model.text_model.embedding_layer.weight,obj.model.text_model.model.lm_head.weight)

    def test_trained_checkpoints_wrong_schema_cross_route_and_frozen_change_rejected(self):
        from mizar_s3_data_prepare.io_utils import digest
        for key in ('delta_reentry_sigmoid0','full'):
            if key==KEYS[0]:
                wrapped,obj=suffix_tests.bundle(key);saved=suffix_tests.payload(key,wrapped)
            else:
                obj=native_tests.instance();saved=full_payload(obj)
            module=runtime.backend(key)
            for field,value in (('schema_version',5),('route','different'),('total_step',1),('cursor',[0,0]),('precision','bfloat16')):
                with self.assertRaises(ValueError):module.checkpoint_contract({**saved,field:value},key)
            bad=copy.deepcopy(saved);bad['contract']['recipe']['epochs']=1;bad['contract_sha256']=digest(bad['contract'])
            with self.assertRaises(ValueError):module.checkpoint_contract(bad,key)
            saved['state_dict']['audio_lm.sep_token'][0]+=1
            with self.assertRaises(ValueError):module.restore_state(obj.model,saved,key)

    def test_native_prompt_token_identity_all_three_with_adqa_question_five_options(self):
        catalog=[dict(id=str(i),row_index=i,question='Is a) part of the question?',
            prompt='Is a) part of the question? a) red b) blue c) wind d) rain e) beep',answer='GOLD_NOT_IN_INPUT') for i in range(3)]
        digests=[]
        for key in KEYS:
            obj=native_public(key);a=arguments.parse(['--model',key])
            report=runtime.audit_inputs(obj,a,catalog)
            self.assertFalse(report['gold_used']);self.assertFalse(report['truncation'])
            digests.append(report['native_prompt_sha256'])
        self.assertEqual(len(set(digests)),1)

    def test_real_three_backends_public_generation_cache_reference_and_original_mmar_parity(self):
        import soundfile as sf
        for key in KEYS:
            obj=native_public(key);ptext='Which sound? a) rain b) wind c) birds d) hum e) beep'
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'real.wav';sf.write(p,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                actual=runtime.generate(obj,[p],ptext,question='Which sound?',verify_cache=True)
                backend=runtime.backend(key)
                extra={'question':'Which sound?'} if key==KEYS[0] else {}
                reference=backend.generate(obj,[p],ptext,observers=False,**extra)
            for k in benchmark.PARITY_KEYS:self.assertEqual(actual[k],reference[k],(key,k))
            self.assertEqual(actual['cache_reference']['status'],'PASS');self.assertEqual(actual['cache_reference']['steps'],3)
            self.assertEqual(actual['audio_encoder_calls'],1);self.assertEqual(actual['checked_forwards'],len(actual['generated_token_ids']))
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertNotIn('generate',obj.model.text_model.model.__dict__)

    def test_adqa_dispatch_eos_and_max100_all_models(self):
        import soundfile as sf
        for key in KEYS:
            obj=native_public(key);lm=obj.model.text_model.model
            for eos in (True,False):
                with torch.no_grad():
                    for p in lm.parameters():p.zero_()
                    if not eos:
                        lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(2)
                with tempfile.TemporaryDirectory() as temp:
                    p=Path(temp)/'a.wav';sf.write(p,torch.ones(1000).numpy(),16000)
                    actual=runtime.generate(obj,[p],'What? a) one b) two',question='What?',verify_cache=True)
                self.assertEqual(actual['generated_token_ids'],[0] if eos else [3]*100)

    def test_corrupt_cache_position_and_exception_hook_context_cleanup(self):
        import soundfile as sf
        for key in KEYS:
            obj=native_public(key);lm=obj.model.text_model.model
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'a.wav';sf.write(p,torch.ones(1000).numpy(),16000)
                with patch.object(lm.model.layers[17].self_attn.q_proj,'forward',side_effect=RuntimeError('injected')):
                    with self.assertRaises(RuntimeError):runtime.generate(obj,[p],'What? a) one b) two',question='What?')
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertNotIn('generate',lm.__dict__)
            if key==KEYS[0]:
                cls=importlib.import_module('samsone356m_s2_l18_28x3_delta_reentry_sigmoid0.adapters').MultiLoRALinear
                self.assertTrue(all(m.active_bank=='primary' for m in lm.modules() if isinstance(m,cls)))


class PipelineTests(unittest.TestCase):
    @contextlib.contextmanager
    def admitted(self, a, generator):
        model={**old_tests.MODEL,'adqa_target':{'model':a.model}}
        with patch.object(benchmark.environment,'check',return_value=old_tests.ENV),\
             patch.object(runtime,'construct',return_value=(object(),model)),\
             patch.object(runtime,'audit_inputs',return_value={'status':'PASS','native_prompt_sha256':'same_tokens'}),\
             patch.object(runtime,'generate',side_effect=generator),contextlib.redirect_stdout(io.StringIO()):yield

    def test_three_complete3000_runs_full_denominator_identity_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';fixture(folder)
            for key in KEYS:
                a=args_for(key,folder);calls=[]
                def generate(_m,_p,prompt,**kw):
                    calls.append(prompt);r=raw_generation(prompt)
                    if kw.get('verify_cache'):r['cache_reference']={'status':'PASS'}
                    return r
                with self.admitted(a,generate):report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report);self.assertEqual(len(calls),3001)
                self.assertEqual(report['rows_completed'],3000);self.assertEqual(report['scoring']['accuracy_percent'],60.)
                self.assertEqual(report['scoring']['invalid'],1200);self.assertEqual(report['scoring']['total'],3000)
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admitted(a,lambda *args,**kw:self.fail('regenerated')):again=benchmark.run(a)
                self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],3000)
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                binding=json.loads((a.output_dir/'run_config.json').read_text())
                self.assertEqual(binding['model'],key);self.assertEqual(binding['scoring_policy'],scoring.POLICY)

    def test_three_full3000_duplicate_gold_and_public_line17_scoring_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';records=fixture(folder)
            records[0].update(multi_choice=['blue',' BLUE ','wind'])
            records[1].update(multi_choice=['red','blue','blue'])
            records[16].update(question_text='At the end of the word, what kind of stop release do you perceive?',
                answer='Fully released',multi_choice=['None','None','Unreleased stop','Fully released'])
            records[145].update(answer='vowel (/a\u028a/)',multi_choice=['vowel (/a\u028a/)','other'])
            records[370].update(answer='Entered',multi_choice=['','Entered','Did not enter'])
            records[415].update(answer='D',multi_choice=['G','D','E','A#'])
            records[1879].update(answer='G',multi_choice=['Em','C','F#m','G'])
            (folder/'eval.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            for key in KEYS:
                a=args_for(key,folder);calls=[]
                def generate(_m,_p,prompt,**kw):
                    calls.append(prompt)
                    if kw['question']==records[16]['question_text']:
                        out={**raw_generation('question 16?'),'generated_text':'d) Fully released'}
                    else:
                        out=raw_generation(prompt)
                        index=int(prompt.split('question ')[1].split('?')[0])
                        special={145:'vowel (/a/)',370:'b) Entered',415:'D',1879:'G'}
                        if index in special:out['generated_text']=special[index]
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report)
                self.assertEqual(report['scoring']['correct'],1801);self.assertEqual(report['scoring']['total'],3000)
                self.assertEqual(report['dataset_audit']['duplicate_choice_rows'],3)
                self.assertEqual(report['dataset_audit']['empty_choice_rows'],1)
                predictions=json.loads((a.output_dir/'predictions.json').read_text())
                self.assertTrue(predictions[0]['correct']);self.assertEqual(predictions[0]['parsed']['choice_index'],1)
                self.assertEqual(predictions[0]['gold_choice_indices'],[0,1])
                self.assertTrue(predictions[1]['correct']);self.assertEqual(predictions[1]['parsed']['choice_indices'],[1,2])
                self.assertIsNone(predictions[1]['parsed']['choice_index'])
                self.assertTrue(predictions[16]['correct']);self.assertEqual(predictions[16]['parsed']['choice_index'],3)
                for index,choice in ((145,0),(370,1),(415,1),(1879,3)):
                    self.assertTrue(predictions[index]['correct'],predictions[index])
                    self.assertEqual(predictions[index]['parsed']['choice_index'],choice)
                self.assertEqual(len(calls),3001)
                with self.admitted(a,lambda *args,**kw:self.fail('completed rows regenerated')):
                    again=benchmark.run(a)
                self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],3000)

    def test_13_plus2987_resume_partial_backup_each_model(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';fixture(folder)
            for key in KEYS:
                a=args_for(key,folder);count=0
                def generate(_m,_p,prompt,**kw):
                    nonlocal count
                    if kw.get('observers',True):
                        count+=1
                        if count==14:raise RuntimeError('interruption')
                    out=raw_generation(prompt)
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],13,first);self.assertEqual(first['scoring']['status'],'NOT_RUN')
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(_m,_p,prompt,**kw):calls.append(prompt);return raw_generation(prompt)
                with self.admitted(a,finish):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),2987)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)

    def test_submission_catalog_and_native_tokens_changes_rejected_before_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';fixture(folder);a=args_for('original',folder)
            a.expected_catalog_sha256='wrong'
            with self.admitted(a,lambda *args,**kw:self.fail('generated')):bad=benchmark.run(a)
            self.assertEqual(bad['failed_phase'],'validate_complete_dataset')
            a.expected_catalog_sha256=None;a.expected_native_prompt_sha256='wrong'
            with self.admitted(a,lambda *args,**kw:self.fail('generated')):bad=benchmark.run(a)
            self.assertEqual(bad['failed_phase'],'validate_native_text')

    def test_json_hf_config_identity_roundtrip_and_actual_change_rejection(self):
        from transformers import LlamaConfig,WhisperConfig
        with tempfile.TemporaryDirectory() as temp:
            a=arguments.parse(['--model','original','--output-dir',str(Path(temp)/'out')])
            model={**old_tests.MODEL,'adqa_target':{'model':'original'},'text_config':LlamaConfig().to_dict(),'whisper_config':WhisperConfig().to_dict()}
            binding=benchmark.identity(a,model,{'catalog_sha256':'c','metadata_sha256':'m'},
                {'native_prompt_sha256':'t'},old_tests.ENV)
            self.assertEqual(binding,json.loads(json.dumps(binding)))
            with storage.output_lock(a.output_dir):
                storage.claim_output(a.output_dir,binding);storage.claim_output(a.output_dir,binding)
                for field in ('checkpoint_sha256','source_sha256','input_catalog_sha256'):
                    with self.assertRaises(ValueError):storage.claim_output(a.output_dir,{**binding,field:'changed'})

    def test_journal_complete_corruption_and_progress_conflict_rejected(self):
        catalog=[dict(id='one',row_index=0,prompt='question 0?')]
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);store=storage.Journal(folder,catalog);store.append(catalog[0],raw_generation('question 0?'))
            (folder/'progress.jsonl').write_text('{"bad":true}\n')
            with self.assertRaises(ValueError):storage.Journal(folder,catalog)
            (folder/'progress.jsonl').write_text('')
            (folder/'raw_generations.jsonl').write_text('{bad}\n')
            with self.assertRaises(ValueError):storage.Journal(folder,catalog)

    def test_cpu_only_rescore_no_audio_weights_torch_and_raw_bytes_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'dataset';fixture(folder);a=args_for('original',folder)
            def generate(_m,_p,prompt,**kw):
                out=raw_generation(prompt)
                if kw.get('verify_cache'):out['cache_reference']={'status':'PASS'}
                return out
            with self.admitted(a,generate):self.assertEqual(benchmark.run(a)['status'],'PASS')
            raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
            script="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('rescore imported ML/audio')
sys.meta_path.insert(0,Block())
sys.argv=['scoring','--source-output-dir',sys.argv[1]]
runpy.run_module('samsone356m_adqa_eval.scoring',run_name='__main__')
"""
            child=subprocess.run([sys.executable,'-B','-c',script,str(a.output_dir)],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr)
            report=json.loads(child.stdout);self.assertEqual(report['accuracy_percent'],60.)
            self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())


class EntryTests(unittest.TestCase):
    def test_three_exact_paths_resources_steps_preview_and_forward_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([j.model for j in jobs],list(KEYS));self.assertEqual(len({str(j.output_dir) for j in jobs}),3)
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.model).absolute())
            cmd=submit.command(j,'fixture');self.assertLess(len(cmd[cmd.index('-j')+1]),60)
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            parsed=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(parsed.checkpoint,j.checkpoint);self.assertEqual(parsed.output_dir,j.output_dir)
        for argv in (['all','--checkpoint','/bad'],['all','--output-dir','/bad'],['all','--check-args','--preflight-only'],['all','--dtype','bfloat16']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)
        self.assertEqual(registry.MODELS['delta_reentry_sigmoid0']['step'],8526)
        self.assertEqual(registry.MODELS['full']['step'],12789);self.assertIsNone(registry.MODELS['original']['step'])

    def test_same_mmar_inference_settings_all_three(self):
        from samsone356m_eval.arguments import protocol as reference
        actual=arguments.protocol();old=reference()
        fields=('dtype','sample_rate','audio_backend','audio_samples','crop','audio_tokens','sep','prompt',
            'prompt_eos_appended','fixed_prompt_length','generation','do_sample','num_beams','use_cache',
            'max_new_tokens','decode_skip_special_tokens','public_api_strip')
        self.assertTrue(all(actual[k]==old[k] for k in fields));self.assertEqual(actual['expected_rows'],3000)

    def test_single_common_data_model_once_independent_failures_and_vc_binding(self):
        for scenario in ('pass','model_fail','data_fail','tokens_differ','vc_fail','cpu_only'):
            with tempfile.TemporaryDirectory() as temp:
                meta=Path(temp)/'eval.jsonl';meta.write_text('{}')
                catalog=[{'fixture':True}];audit={'catalog_sha256':'catalog','metadata_sha256':common.file_sha(meta)}
                calls=[];pre=[]
                def check(job,rows):
                    pre.append(job.model);self.assertIs(rows,catalog)
                    if scenario=='model_fail' and job.model==KEYS[0]:raise ValueError('model failed')
                    return {'status':'READY_FOR_GPU','text':{'native_prompt_sha256':'different' if scenario=='tokens_differ' and job.model=='full' else 'same'}}
                def vc(*args,**kw):
                    calls.append(args[0]);return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='mock',stderr='')
                with patch.object(data,'prepare',side_effect=ValueError('bad') if scenario=='data_fail' else None,return_value=([],audit,catalog)) as prepare,\
                     patch.object(preflight,'check',side_effect=check),patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    result=submit.main(['all','--metadata-json',str(meta),'--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(prepare.call_count,1);self.assertEqual(len(pre),0 if scenario=='data_fail' else 3)
                self.assertEqual(len(calls),0 if scenario in ('data_fail','cpu_only') else 2 if scenario in ('model_fail','tokens_differ') else 3)
                self.assertEqual(result,0 if scenario in ('pass','cpu_only') else 1)
                for cmd in calls:
                    parsed=arguments.parse(shlex.split(cmd[-1])[3:])
                    self.assertEqual(parsed.expected_catalog_sha256,'catalog');self.assertEqual(parsed.expected_native_prompt_sha256,'same')

    def test_actual_bash_chain_and_fresh_preview_no_torch_or_assets(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            for name in ('run_samsone356m_adqa_eval_3090.sh','run_samsone356m_adqa_eval_4090.sh'):
                child=subprocess.run([bash,str(common.ROOT/name),'all','--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
                self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),3)
                for line in child.stdout.splitlines():
                    cmd=json.loads(line)['vc_args']
                    self.assertEqual((cmd[cmd.index('-p')+1],cmd[cmd.index('-g')+1]),('pdgpu-3090','1'))
        script="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('preview imported ML/audio')
sys.meta_path.insert(0,Block())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets','--dataset-dir','/missing_data']
runpy.run_module('samsone356m_adqa_eval.submit',run_name='__main__')
"""
        child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),3)

    def test_parent_code_bytes_preserved_and_rm_original_suffix(self):
        parents=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
        for n,sha in parents.items():self.assertEqual(hashlib.sha256((ROOT/n).read_bytes()).hexdigest(),sha,n)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])
