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


def source_fixture(text,path,dataset_dir=None,native_model=None):
    """Explicit learned-value + step214 metadata fixture, not a 214-step run."""
    native=native_model if native_model is not None else native_bundle(text)[0]
    recurrent.install(native.text_model.model)
    wrapped=model.TrainingModel(native)
    with torch.no_grad():
        for name,p in wrapped.named_parameters():
            if p.requires_grad:p.add_(.003)
    source=json.loads((PACKAGE/'source_contract_498.json').read_text(encoding='utf-8'))
    g=contract.geometry(272824)
    dataset_dir=Path(dataset_dir) if dataset_dir else Path(path).parent/'fixture/samsone prepared'
    seal=data.verify_dataset(dataset_dir)['seal_sha256'] if dataset_dir.exists() else 'fixture-dataset'
    bind=dict(recipe=source['recipe'],code=source['code'],geometry=g,dataset_seal=seal,
        context_limit=8192,initialization={'sha256':source['published_sha256'],'bytes':123})
    opt=optimization.build_optimizer(wrapped,g);optimization.set_lrs(opt,214,g)
    payload=checkpoint.payload(wrapped,opt,bind,214,[checkpoint.rng_state(torch.device('cpu'))]*8,model.frozen_digest(wrapped))
    # Deliberately invalid training-state contents prove model-only loading
    # does not inspect/restore optimizer, RNG or moments from this fixture.
    payload['optimizer']={'fixture_ignored':True};payload['random_state_by_rank']=['fixture_ignored']
    torch.save(payload,path)
    return payload['state_dict']


def constructor(args,**kwargs):
    native,instance,audit=native_bundle(args.text_model_dir)
    init=importlib.import_module(NAME+'.initialization')
    audit.update(init.load_model_checkpoint(native,args.checkpoint))
    return instance,audit


def build_fixture_bundle(text,path):
    from types import SimpleNamespace
    init=importlib.import_module(NAME+'.initialization')
    with patch.object(init,'construct',side_effect=constructor):
        return model.build(SimpleNamespace(checkpoint=path,text_model_dir=str(text)),torch.device('cpu'))


published_fixture=source_fixture
base.published_fixture=source_fixture
base.constructor=constructor
base.build_fixture_bundle=build_fixture_bundle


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
        for value in ('schema=498','physical32 logical47','queryRMSNorm BODY_LAST_ONLY same_position_injection learned_output_inherited',
                'step214_model_only_init inherit_all_routers_acoustic no_rezero','step0',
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

    # The parent method assumes a published BF16 source and fresh new modules.
    # The replacement below checks the actual new initialization contract.
    test_published_strict_complete_transfer_and_seven_group_checkpoint_rejection=None

    def test_step214_strict_all_tensors_inherited_new_optimizer_rng_and_schedule(self):
        path=self.folder/'step214.ckpt';state=source_fixture(self.text,path)
        wrapped,instance,audit=build_fixture_bundle(self.text,path)
        for name,value in state.items():self.assertTrue(torch.equal(value,wrapped.state_dict()[name]),name)
        core=wrapped.audio_lm.text_model.model.model
        self.assertTrue(bool(core.acoustic.o.weight.ne(0).all()))
        self.assertTrue(torch.equal(core.acoustic.query_norm.weight,torch.full((16,),1.003)))
        self.assertTrue(all(bool(r.weight.ne(0).all()) for r in core.routers.values()))
        self.assertTrue(audit['all_model_tensors_inherited']);self.assertEqual(audit['source_step'],214)
        for name in ('optimizer_loaded','scheduler_loaded','rng_loaded','data_cursor_loaded',
                'output_projection_rezeroed','query_norm_reset','fresh_original_routers_initialized'):
            self.assertFalse(audit[name],name)
        self.assertEqual(audit['acoustic_added_parameters'],102416)
        g=contract.geometry(272824);opt=optimization.build_optimizer(wrapped,g)
        self.assertFalse(opt.state);self.assertEqual(len(opt.param_groups),7)
        self.assertTrue(all(group['lr']==1e-6 for group in opt.param_groups))
        self.assertEqual((g['total_steps'],g['warmup_steps']),(4264,214))
        # Loading the tensors itself must not restore or consume global RNG.
        torch.manual_seed(9876);rng=torch.get_rng_state().clone()
        init=importlib.import_module(NAME+'.initialization')
        native,_,_=native_bundle(self.text);rng=torch.get_rng_state().clone()
        init.load_model_checkpoint(native,path);self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_step214_bad_source_recipe_step_state_alias_frozen_and_race_rejected(self):
        path=self.folder/'step214.ckpt';source_fixture(self.text,path)
        original=torch.load(path,weights_only=True);init=importlib.import_module(NAME+'.initialization')
        def bad_recipe(value):
            value['contract']['recipe']['acoustic']['version']='all-token-wrong'
            value['contract_sha256']=contract.digest(value['contract'])
        def bad_alias(value):value['state_dict']['audio_lm.text_model.model.lm_head.weight']=value['state_dict']['audio_lm.text_model.model.lm_head.weight']+1
        def bad_shape(value):
            name=next(n for n in value['state_dict'] if n.endswith('acoustic.o.weight'))
            value['state_dict'][name]=value['state_dict'][name][:1]
        def bad_dtype(value):
            name=next(n for n in value['state_dict'] if n.endswith('acoustic.q.weight'))
            value['state_dict'][name]=value['state_dict'][name].bfloat16()
        for mutate in (lambda v:v.update(schema_version=496),lambda v:v.update(total_step=213),bad_recipe,bad_alias,bad_shape,bad_dtype,
                lambda v:v.update(frozen_sha256='bad'),
                lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if n.endswith('acoustic.query_norm.weight')))):
            bad=copy.deepcopy(original);mutate(bad);torch.save(bad,path)
            native,_,_=native_bundle(self.text)
            with self.assertRaises(ValueError):init.load_model_checkpoint(native,path)
        torch.save(original,path);native,_,_=native_bundle(self.text)
        real=contract.identity(path)
        with patch.object(contract,'identity',side_effect=[real,dict(real,sha256='changed')]):
            with self.assertRaisesRegex(ValueError,'changed'):init.load_model_checkpoint(native,path)

    def test_actual_cpu_admission_no_audio_scan_and_hash_rejection(self):
        from types import SimpleNamespace
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=base.fixture(self.folder/'fixture',9);path=self.folder/'step214.ckpt';source_fixture(self.text,path)
        init=importlib.import_module(NAME+'.initialization')
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'out',index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',resume_checkpoint=None,
            job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(init,'construct',side_effect=constructor),patch.object(AudioAuditor,'stat',side_effect=AssertionError('no audio stat')),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no CPU decode')):
            config=preflight.prepare(args)
        self.assertEqual(config['resume_step'],0);self.assertIsNone(config['resume_checkpoint'])
        self.assertEqual(config['contract']['initialization'],contract.identity(path))
        self.assertEqual(config['model_audit']['source_step'],214)
        self.assertEqual(config['contract']['recipe']['acoustic']['parameters'],345024)
        wrong=torch.load(path,weights_only=True);wrong['contract']['dataset_seal']='other-data'
        wrong['contract_sha256']=contract.digest(wrong['contract']);torch.save(wrong,path)
        with patch.object(init,'construct',side_effect=constructor):
            with self.assertRaisesRegex(ValueError,'different sealed'):preflight.prepare(args)

    def test_real_vendor_noinit_lm_nan_placeholders_loaded_before_strict_mesh_install(self):
        import shutil
        from samsone.models.text.lm import HuggingFaceLM
        path=self.folder/'step214.ckpt';state=source_fixture(self.text,path)
        native,_,_=native_bundle(self.text)
        config=copy.deepcopy(native.text_model.model.config);config.vocab_size=49152;config.torch_dtype=torch.bfloat16
        text=self.folder/'noinit-text';shutil.copytree(self.text,text);config.save_pretrained(text)
        # Execute the actual vendored no-pretrained/no_init_weights constructor,
        # including full tokenizer and34111 pruning; only hidden width is tiny.
        native.text_model=HuggingFaceLM(str(text),prune_tokens_map_path=str(base.common.PACKAGE/'prune_map.json'),
            load_pretrained_weights=False)
        parameters=dict(native.named_parameters())
        with torch.no_grad():
            # Deterministic allocator contents: no_init_weights may leave these
            # values in production. Their values must never be used as weights.
            for p in native.parameters():p.fill_(float('nan'))
        tensor=native.text_model.model.model.layers[0].self_attn.q_proj.weight
        self.assertFalse(torch.equal(tensor,tensor))
        with self.assertRaisesRegex(ValueError,'inherited values changed'):
            recurrent.install(native.text_model.model)
        init=importlib.import_module(NAME+'.initialization');original=recurrent.install;captured=[]
        def checked_install(lm):
            self.assertTrue(all(bool(torch.isfinite(v).all()) for v in lm.model.state_dict().values()))
            for name,value in lm.model.state_dict().items():
                self.assertTrue(torch.equal(value,state['audio_lm.text_model.model.model.'+name]),name)
            captured.append(True)
            return original(lm)
        rng=torch.get_rng_state().clone()
        with patch.object(recurrent,'install',side_effect=checked_install):
            audit=init.load_model_checkpoint(native,path)
        self.assertEqual(captured,[True]);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(audit['native_model_loaded_before_mesh_install'])
        for name,value in native.state_dict().items():
            self.assertTrue(bool(torch.isfinite(value).all()),name)
            self.assertTrue(torch.equal(value,state['audio_lm.'+name]),name)
        current=dict(native.named_parameters())
        for name,p in parameters.items():self.assertIs(p,current[name],name)
        self.assertIs(native.text_model.embedding_layer.weight,native.text_model.model.lm_head.weight)

    def test_nonfinite_source_rejected_before_mesh_install(self):
        path=self.folder/'step214.ckpt';source_fixture(self.text,path)
        saved=torch.load(path,weights_only=True)
        saved['state_dict']['audio_lm.text_model.model.model.layers.0.self_attn.q_proj.weight'].view(-1)[0]=float('nan')
        torch.save(saved,path);native,_,_=native_bundle(self.text)
        init=importlib.import_module(NAME+'.initialization')
        with patch.object(recurrent,'install',side_effect=AssertionError('bad source must fail first')):
            with self.assertRaisesRegex(ValueError,'invalid initialization tensor'):
                init.load_model_checkpoint(native,path)

    def test_real_construct_preflight_bf16_config_fp32_source_full_whisper_and_native_forward(self):
        import shutil
        from types import SimpleNamespace
        from transformers import WhisperConfig,WhisperModel
        from samsone.models.text import lm as native_lm
        from samsone.models import projectors
        from samsone.models.audio.encoders import WhisperAudioEncoder,AudioEncoderWithPooling
        from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
        f=base.fixture(self.folder/'fixture',9);source,_,_=native_bundle(self.text)
        whisper=WhisperAudioEncoder.__new__(WhisperAudioEncoder);torch.nn.Module.__init__(whisper)
        whisper.encoder=WhisperModel(WhisperConfig.from_pretrained(base.common.WHISPER_CONFIG_DIR,local_files_only=True)).encoder
        source.audio_encoder=AudioEncoderWithPooling(whisper,FixedLengthAudioEmbeddingsPooler())
        config=copy.deepcopy(source.text_model.model.config);config.vocab_size=49152;config.torch_dtype=torch.bfloat16
        text=self.folder/'tiny-bf16-text';shutil.copytree(self.text,text);config.save_pretrained(text)
        path=self.folder/'step214.ckpt';state=source_fixture(self.text,path,native_model=source)
        # Execute real prepare -> build -> construct -> vendor factories ->
        # loader -> FP32 policy -> native feature extractor. Only LM width and
        # projector output width shrink; WhisperTiny/tokenizer/config assets,
        # source validation and every initialization operation remain real.
        real_lm=native_lm.HuggingFaceLM;real_projector=projectors.NonLinearProjector;real_build=model.build
        observed=[];built=[]
        def make_lm(_path,*args,**kwargs):
            value=real_lm(str(text),*args,**kwargs)
            dtype=value.model.model.embed_tokens.weight.dtype;observed.append(str(dtype))
            self.assertEqual(dtype,torch.bfloat16)
            print('REAL_CONSTRUCT_DTYPE',json.dumps(dict(target=str(dtype),source=str(state['audio_lm.text_model.model.model.embed_tokens.weight'].dtype))),flush=True)
            return value
        def capture(*args,**kwargs):
            value=real_build(*args,**kwargs);built.append(value);return value
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'new-run',index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',resume_checkpoint=None,
            job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(native_lm,'HuggingFaceLM',side_effect=make_lm),patch.object(projectors,'NonLinearProjector',side_effect=lambda inp,out,**kw:real_projector(inp,16,**kw)),patch.object(model,'build',side_effect=capture):
            admission=preflight.prepare(args)
        self.assertEqual(observed,['torch.bfloat16']);self.assertEqual(len(built),1)
        wrapped,instance,audit=built[0]
        for name,value in wrapped.state_dict().items():self.assertTrue(torch.equal(value,state[name]),name)
        self.assertEqual(admission['resume_step'],0);self.assertIsNone(admission['resume_checkpoint'])
        self.assertTrue(audit['native_model_loaded_before_mesh_install'])
        self.assertTrue(audit['native_target_float32_before_load'])
        self.assertIn('torch.bfloat16',audit['construction_dtypes'])
        self.assertTrue(all(p.dtype==torch.float32 for p in wrapped.parameters()))
        opt=optimization.build_optimizer(wrapped,contract.geometry(272824))
        self.assertFalse(opt.state);self.assertTrue(all(g['lr']==1e-6 for g in opt.param_groups))
        records=data.Records(admission['index_dir']);self.addCleanup(records.close)
        dataset=data.AudioDataset(records,instance);batch=data.collate([dataset[0]],self.tokenizer)
        with torch.no_grad():loss=wrapped(batch)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(wrapped.audio_lm.text_model.model.model.last_layer_trace,contract.TRACE)

    def test_source_embedding_errors_distinguish_shape_dtype_and_nonfinite(self):
        path=self.folder/'step214.ckpt';source_fixture(self.text,path)
        original=torch.load(path,weights_only=True);name='audio_lm.text_model.model.model.embed_tokens.weight'
        init=importlib.import_module(NAME+'.initialization')
        for reason,change in (('shape',lambda v:v[:1]),('dtype',lambda v:v.bfloat16()),
                ('nonfinite',lambda v:torch.full_like(v,float('nan')))):
            bad=copy.deepcopy(original);bad['state_dict'][name]=change(bad['state_dict'][name]);torch.save(bad,path)
            native,_,_=native_bundle(self.text)
            with self.assertRaisesRegex(ValueError,'invalid initialization tensor '+reason) as error:
                init.load_model_checkpoint(native,path)
            if reason=='dtype':self.assertIn('source=torch.bfloat16 expected=torch.float32',str(error.exception))
