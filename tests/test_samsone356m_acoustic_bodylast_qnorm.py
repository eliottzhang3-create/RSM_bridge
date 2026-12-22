"""Isolated body-last queries, plus inherited acoustic and real Gloo checks."""
import copy
import importlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
import torch
import test_samsone356m_acoustic_qnorm as base
from build_samsone356m_acoustic_bodylast_qnorm import NAME,PACKAGE,PARENT,SCHEMA,PREFIX

ROOT=Path(__file__).resolve().parents[1]
for _name in ('contract','model','recurrent','data','optimization','checkpoint','preflight','train','smoke','staging','acoustic','frontend'):
    globals()[_name]=importlib.import_module(NAME+'.'+_name)
    setattr(base,_name,globals()[_name])
base.NAME=NAME
base.PACKAGE=PACKAGE
base.SCHEMA=SCHEMA
base.PREFIX=PREFIX
# Keep base.PARENT at495: the inherited zero-branch check compares against
# the pre-acoustic architecture. The tests below also compare against496.
native_bundle=base.native_bundle
tiny_bundle=base.tiny_bundle
published_fixture=base.published_fixture
constructor=base.constructor
build_fixture_bundle=base.build_fixture_bundle


class Tests(base.Tests):
    def launch(self,config,stop=None):
        original=base.subprocess.Popen
        def launch(command,*args,**kwargs):
            command=[str(ROOT/'tests/samsone356m_acoustic_bodylast_qnorm_cpu_worker.py')
                if Path(str(value)).name=='samsone356m_acoustic_qnorm_cpu_worker.py' else value for value in command]
            return original(command,*args,**kwargs)
        with patch.object(base.subprocess,'Popen',side_effect=launch):
            return super().launch(config,stop)

    def test_actual_bash_cpu_failure_zero_submit_and_single_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((PACKAGE.parent/('run_'+NAME+'_3090.sh')).read_bytes())
        preview=subprocess.run([bash,str(wrapper),'--check-args'],capture_output=True,text=True)
        self.assertEqual(preview.returncode,0,preview.stderr)
        for value in ('schema=498','physical32 logical47','queryRMSNorm BODY_LAST_ONLY same_position_injection outputZero',
                'params373854 acoustic345024 heads4x32','acoustic2e-4 seven_named_groups'):
            self.assertIn(value,preview.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True)
        conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'vc.txt'
        env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),wrapper.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        args=capture.read_text().splitlines();self.assertEqual(args.count('submit'),1)
        for key,value in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(args[args.index(key)+1],value)

    def test_text_views_match_parent_and_spans_exclude_answers_and_preserve_manifest(self):
        f,index,records,wrapped,dataset=self.make_data()
        parent=importlib.import_module(PARENT.name+'.data')
        original=parent.Records(parent.build_index(f.output,self.text,self.folder/'oldcache'));self.addCleanup(original.close)
        for i in range(len(records)):
            for item,old in ((records[i],original[i]),(records[i]['epoch2'],original[i]['epoch2'])):
                view={k:v for k,v in item.items() if k not in ('body_token_ids','body_end_positions','epoch2')}
                oldview={k:v for k,v in old.items() if k!='epoch2'}
                self.assertEqual(view,oldview)
                ends=item['body_end_positions'];self.assertEqual(len(set(ends)),4)
                for slot,p in enumerate(ends):
                    self.assertGreaterEqual(p,0);self.assertEqual(item['body_token_ids'][p],slot)
                    self.assertEqual(p,max(j for j,x in enumerate(item['body_token_ids']) if x==slot))
                    self.assertFalse(item['response'][p])
        self.assertEqual((index/'permutation_plan.jsonl').read_bytes(),(original.root/'permutation_plan.jsonl').read_bytes())
        for field in ('permutation_audit','staging'):self.assertEqual(records.seal[field],original.seal[field])
        audit=records.seal['body_last_audit']
        self.assertEqual(audit['query_tokens_by_epoch'],[4*len(records)]*2)
        self.assertEqual(audit['empty_bodies_by_epoch'],[0,0])
        before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        self.assertEqual(data.build_index(f.output,self.text,self.folder/'cache'),index)
        for p,v in before.items():self.assertEqual(p.read_bytes(),v)
        for epoch in (0,1):
            dataset.set_epoch(epoch);b=data.collate([dataset[0]],self.tokenizer)
            self.assertEqual(int(b['post_option_mask_batch'].sum()),4)
            self.assertFalse(bool((b['post_option_mask_batch']&b['response_mask_batch'].bool()).any()))

    def test_body_last_independent_character_endpoint_duplicate_punctuation_empty_and_gold_blind(self):
        row=dict(sample_key='endpoint',source_dataset='fixture',question='Which a) question sound?',
            choices=['same word.  ','same word. ','中文','nested a) marker d) tail! '])
        row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        row['answer']='a) '+row['choices'][0]
        ds=data.text_dataset(self.tokenizer);encoded=data.encode_record(row,ds)
        offsets=self.tokenizer(ds.text_preprocessor(row['input'])+ds.response_prefix,return_offsets_mapping=True)['offset_mapping']
        prefix=row['question'];expected=[]
        for slot,body in enumerate(row['choices']):
            prefix+=' '+chr(97+slot)+') '+body
            if not ds.text_preprocessor(body).strip():expected.append(-1);continue
            last=len(ds.text_preprocessor(prefix).rstrip())-1
            positions=[j for j,(a,b) in enumerate(offsets) if a<=last<b]
            self.assertEqual(len(positions),1);expected.append(positions[0])
        self.assertEqual(encoded['body_end_positions'],expected)
        self.assertEqual(expected[2],-1);self.assertLess(expected[0],expected[1])
        for slot,p in enumerate(expected):
            if p>=0:self.assertEqual(encoded['body_token_ids'][p],slot)
        for answer in ('b) '+row['choices'][1],'d) '+row['choices'][3]):
            changed=data.encode_record(dict(row,answer=answer,gold_option_index=3,gold_letter='d'),ds)
            self.assertEqual(changed['body_end_positions'],expected)

    def test_all_empty_body_row_keeps_ce_and_connected_zero_acoustic_gradients(self):
        from test_samsone_s2_data_prepare import Fixture
        folder=self.folder/'fixture';folder.mkdir();f=Fixture(folder);f.rows=f.rows[:2]
        row=f.rows[0];row['choices']=['中文','音频','声音','空白'];row['gold_choice']=row['choices'][0]
        row['answer']='a) '+row['gold_choice']
        row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        f.histories[0]['choices']=row['choices'];f.save();f.run()
        index=data.build_index(f.output,self.text,self.folder/'cache');records=data.Records(index);self.addCleanup(records.close)
        self.assertEqual(len(records),2)
        audit=records.seal['body_last_audit']
        self.assertEqual(audit['query_tokens_by_epoch'],[4,4]);self.assertEqual(audit['empty_bodies_by_epoch'],[4,4])
        self.assertEqual(audit['no_query_rows_by_epoch'],[1,1])
        wrapped,instance,_=tiny_bundle(self.text);dataset=data.AudioDataset(records,instance)
        for epoch in (0,1):
            dataset.set_epoch(epoch);record,_=dataset[0]
            self.assertEqual(record['body_end_positions'],[-1]*4)
            self.assertEqual(set(record['option_ids'])-{-1},{0,1,2,3})
            b=data.collate([dataset[0]],self.tokenizer);self.assertFalse(bool(b['post_option_mask_batch'].any()))
            wrapped.zero_grad(set_to_none=True);loss=wrapped(b);self.assertTrue(bool(torch.isfinite(loss)));loss.backward()
            for p in wrapped.audio_lm.text_model.model.model.acoustic.parameters():
                self.assertIsNotNone(p.grad);self.assertEqual(int(p.grad.count_nonzero()),0)

    def test_nonzero_output_body_last_query_and_same_position_only_both_epochs(self):
        f,index,records,wrapped,dataset=self.make_data();core=wrapped.audio_lm.text_model.model.model;core.audit_mode=True
        with torch.no_grad():core.acoustic.o.weight.normal_(0,.02)
        for epoch in (0,1):
            dataset.set_epoch(epoch);pairs=[dataset[0],dataset[1]];b=data.collate(pairs,self.tokenizer)
            inputs=frontend.prepare_inputs(wrapped.audio_lm,b);captured=[]
            handle=core.acoustic.query_norm.register_forward_pre_hook(lambda m,a:captured.append(a[0].detach().clone()))
            try:wrapped.audio_lm.text_model.model(**inputs)
            finally:handle.remove()
            audit=core.last_audit
            for i,(record,_) in enumerate(pairs):
                positions=[52+p for p in record['body_end_positions'] if p>=0]
                self.assertEqual(inputs['option_mask'][i].nonzero().flatten().tolist(),positions)
                self.assertEqual(tuple(captured[i].shape),(4,16))
                self.assertTrue(torch.equal(captured[i],audit['core0_output'][i,positions]))
            delta=audit['acoustic_delta'];self.assertEqual(int(delta[~inputs['option_mask']].count_nonzero()),0)
            self.assertGreater(float(delta.abs().sum()),0.)
            torch.testing.assert_close(audit['core1_injected_input'],audit['core1_input']+delta,rtol=0,atol=0)
            for name in ('write_1_query','read_final_query'):self.assertTrue(torch.equal(audit[name],audit['core1_input']))

    def test_initial_state_logits_common_gradients_equal_alltoken_parent496(self):
        f,index,records,wrapped,dataset=self.make_data()
        oldmodel=importlib.import_module(PARENT.name+'.model');oldrec=importlib.import_module(PARENT.name+'.recurrent')
        olddata=importlib.import_module(PARENT.name+'.data');native,instance,_=native_bundle(self.text)
        oldrec.install(native.text_model.model);reference=oldmodel.TrainingModel(native)
        for name,value in wrapped.state_dict().items():self.assertTrue(torch.equal(value,reference.state_dict()[name]),name)
        parent_records=olddata.Records(olddata.build_index(f.output,self.text,self.folder/'oldcache'));self.addCleanup(parent_records.close)
        oldset=olddata.AudioDataset(parent_records,instance)
        b=data.collate([dataset[0],dataset[1]],self.tokenizer);oldb=olddata.collate([oldset[0],oldset[1]],self.tokenizer)
        self.assertGreater(int(oldb['post_option_mask_batch'].sum()),int(b['post_option_mask_batch'].sum()))
        captures={};handles=[]
        for label,w in (('new',wrapped),('old',reference)):
            handles.append(w.audio_lm.text_model.model.register_forward_hook(lambda m,a,out,label=label:captures.update({label:out.logits})))
        try:actual=wrapped(b);expected=reference(oldb)
        finally:
            for h in handles:h.remove()
        self.assertTrue(torch.equal(captures['new'],captures['old']));self.assertTrue(torch.equal(actual,expected))
        actual.backward();expected.backward();oldparams=dict(reference.named_parameters())
        for name,p in wrapped.named_parameters():
            if '.acoustic.' not in name and p.grad is not None:self.assertTrue(torch.equal(p.grad,oldparams[name].grad),name)

    def test_same_shape_parent_resume_and_old_index_rejected_even_with_new_header(self):
        f,index,records,wrapped,dataset=self.make_data();g=contract.geometry(100,1,1,2)
        opt=optimization.build_optimizer(wrapped,g);b=data.collate([dataset[0]],self.tokenizer)
        base.update(wrapped,[b],[True],opt);optimization.set_lrs(opt,1,g)
        bind={'recipe':copy.deepcopy(contract.RECIPE),'geometry':g}
        saved=checkpoint.payload(wrapped,opt,bind,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,bind),1)
        old=importlib.import_module(PARENT.name+'.checkpoint');oldcontract=importlib.import_module(PARENT.name+'.contract')
        with self.assertRaises(ValueError):old.validate(saved,wrapped,opt,bind)
        fake=copy.deepcopy(saved);fake['contract']['recipe']=copy.deepcopy(oldcontract.RECIPE)
        fake['contract_sha256']=contract.digest(fake['contract'])
        with self.assertRaises(ValueError):checkpoint.validate(fake,wrapped,opt,bind)
        olddata=importlib.import_module(PARENT.name+'.data')
        oldindex=olddata.build_index(f.output,self.text,self.folder/'oldcache')
        with self.assertRaises(ValueError):data.verify_index(oldindex)
