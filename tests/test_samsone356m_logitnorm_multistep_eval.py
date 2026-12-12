"""Real native32/56-slot concat gate numerics; production assets remain remote."""
import contextlib
import copy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import weakref
import unittest
from unittest.mock import patch
import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_logitnorm_multistep_eval import arguments, registry, recurrent, runtime, benchmark, submit, preflight as eval_preflight, data
from samsone356m_s2_multipass_option_logitnorm import contract, model, checkpoint, preflight, recurrent as training
from samsone356m_eval import arguments as native_arguments
from samsone_eval import storage
import test_samsone356m_eval as native_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests
from samsone356m_adqa_eval import scoring as adqa_scoring, arguments as adqa_arguments
from test_samsone356m_multipass_option_logitnorm import tiny_bundle
from test_samsone356m_s2_l14_25x3_concat_gate import tokenizer_files

ROOT=Path(__file__).resolve().parents[1]
MODEL=registry.KEY


def job_args(step,task,*extra):
    return arguments.parse(['--step',str(step),'--benchmark',task,*extra])


def learned_gate(decoder):
    with torch.no_grad():
        decoder.shared_gate.linear.weight.normal_(0,.03)
        decoder.shared_gate.linear.bias.fill_(-.4)


def instance(attention='sdpa', cached=True):
    obj=native_tests.instance(attention)
    lm=obj.model.text_model.model;lm.config.use_cache=False
    training.install(lm);learned_gate(lm.model)
    if cached:recurrent.enable(lm)
    obj.model.eval().requires_grad_(False);obj._s2_eval_model=MODEL
    return obj


def complete_tokenizer_instance(folder):
    token_dir=folder/'tokens';tokenizer_files(token_dir)
    wrapped,bundle,_=tiny_bundle(token_dir)
    from samsone.inference.models import Samsone356M
    obj=Samsone356M.__new__(Samsone356M);obj.__dict__.update(vars(bundle))
    obj.device=torch.device('cpu');obj.dtype=torch.float32;obj.max_new_tokens=100
    obj.model.text_model.tokens_map={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    obj._original_to_pruned_token_id={v:k for k,v in obj.model.text_model.tokens_map.items()}
    features=obj.feature_extractor
    class Features(torch.nn.Module):
        def forward(self,*values):return features(*values)
    obj.feature_extractor=Features();learned_gate(obj.model.text_model.model.model)
    wrapped.eval();recurrent.enable(obj.model.text_model.model);obj.model.eval().requires_grad_(False)
    obj._s2_eval_model=MODEL
    return obj


def actual_payload(wrapped,init_sha=contract.RELEASED_SHA256,step=12789):
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(272824),
           initialization={'sha256':init_sha},execution=dict(kind='formal',smoke_updates=None),dataset_seal='historical_sealed_s2',code='historical_training_sha')
    optimizer=preflight.build_optimizer(wrapped,c['geometry'])
    return checkpoint.payload(wrapped,optimizer,c,step,[],model.frozen_digest(wrapped))


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_learned_gate_eager_sdpa_six_increments_and_chunks_vs_original_training(self):
        for backend in ('eager','sdpa'):
            obj=instance(backend,cached=False);lm=obj.model.text_model.model
            reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
            parameters={n:id(p) for n,p in lm.named_parameters()};state={n:v.clone() for n,v in lm.state_dict().items()}
            recurrent.enable(lm)
            for length in (3,55,107):
                prefix=torch.randn(1,length,16);whole=prefix;mask=torch.ones(1,length,dtype=torch.long);past=None
                with torch.inference_mode():
                    for step in range(6):
                        out=lm.model(inputs_embeds=prefix if step==0 else embed,attention_mask=mask,past_key_values=past,use_cache=True)
                        past=out.past_key_values
                        expected=reference(inputs_embeds=whole,attention_mask=mask,use_cache=False)
                        torch.testing.assert_close(out.last_hidden_state,expected.last_hidden_state[:,-out.last_hidden_state.shape[1]:],rtol=1e-4,atol=1e-4)
                        got=lm.lm_head(out.last_hidden_state[:,-1]);want=lm.lm_head(expected.last_hidden_state[:,-1])
                        torch.testing.assert_close(got,want,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(got.argmax(-1),want.argmax(-1)))
                        self.assertEqual(lm.model.last_layer_trace,contract.SCHEDULE);self.assertEqual(lm.model.last_gate_trace,(1,2,3))
                        self.assertEqual(lm.model.last_final_norm_calls,1)
                        self.assertEqual([past.get_seq_length(i) for i in range(56)],[whole.shape[1]]*56)
                        embed=torch.randn(1,2 if step==3 else 1,16);whole=torch.cat((whole,embed),1)
                        mask=torch.ones(1,whole.shape[1],dtype=torch.long)
                self.assertNotEqual(past.layers[13].keys.data_ptr(),past.layers[25].keys.data_ptr())
                self.assertFalse(torch.equal(past.layers[13].keys,past.layers[25].keys))
            self.assertEqual(parameters,{n:id(p) for n,p in lm.named_parameters()})
            self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in state.items()))
            self.assertEqual([l.self_attn.layer_idx for l in lm.model.layers],list(range(32)))
            with self.assertRaises(ValueError):recurrent.enable(lm)

    def test_gate_first_pass_inputs_all_positions_and_three_shared_calls(self):
        obj=instance();lm=obj.model.text_model.model;decoder=lm.model
        seen=[];boundaries=[];handles=[];counter=[]
        for i,layer in enumerate(decoder.layers):
            handles.append(layer.register_forward_pre_hook(lambda m,v,i=i:counter.append(i)))
        def gate(m,values,out):
            candidate,previous=values
            g=torch.sigmoid(torch.nn.functional.linear(torch.cat((candidate,previous),-1),m.linear.weight,m.linear.bias))
            torch.testing.assert_close(out,g*candidate+(1-g)*previous,rtol=0,atol=0)
            boundaries.append(len(counter));seen.append((candidate.clone(),previous.clone(),out.clone()))
        handles.append(decoder.shared_gate.register_forward_hook(gate))
        with torch.inference_mode():decoder(inputs_embeds=torch.randn(1,55,16),use_cache=True)
        for h in handles:h.remove()
        self.assertEqual(boundaries,[25,37,49]);self.assertEqual(len(seen),3)
        self.assertEqual(seen[0][0].shape,(1,55,16))
        self.assertFalse(torch.equal(seen[0][0],seen[0][1]))
        self.assertTrue(torch.equal(seen[1][1],seen[0][2]));self.assertTrue(torch.equal(seen[2][1],seen[1][2]))

    def test_public_api_eos100_and_observation_cleanup_without_parameter_changes(self):
        import soundfile as sf
        for eos in (True,False):
            obj=instance();lm=obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
            state={n:v.clone() for n,v in obj.model.state_dict().items()}
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'audio.wav';sf.write(p,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[p],'WHAT? a) one b) two',verify_cache=True)
                plain=runtime.generate(obj,[p],'WHAT? a) one b) two',observers=False)
                with patch.object(lm,'forward',side_effect=RuntimeError('explicit generation failure')):
                    with self.assertRaises(RuntimeError):runtime.generate(obj,[p],'question')
            self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
            for k in ('generated_token_ids','generated_text','prefix','prompt_token_ids'):self.assertEqual(observed[k],plain[k])
            self.assertEqual(observed['cache_reference']['status'],'PASS');self.assertEqual(observed['audio_encoder_calls'],1)
            self.assertEqual(observed['checked_forwards'],len(observed['generated_token_ids']))
            self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ');self.assertNotIn(0,observed['prompt_token_ids'])
            self.assertNotIn('generate',lm.__dict__)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in state.items()))

    def test_complete_official_tokenizer_native_generation_real_head_and_cache_reference(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);obj=complete_tokenizer_instance(folder)
            p=folder/'audio.wav';sf.write(p,torch.ones(1600).numpy()*.3,16000,subtype='PCM_16')
            got=runtime.generate(obj,[p],'Which sound? a) rain b) wind',verify_cache=True)
            plain=runtime.generate(obj,[p],'Which sound? a) rain b) wind',observers=False)
            for key in ('generated_token_ids','generated_text','prefix','prompt_token_ids'):self.assertEqual(got[key],plain[key])
            self.assertEqual(got['cache_reference']['status'],'PASS');self.assertEqual(got['cache_reference']['steps'],3)
            self.assertTrue(all(0<=i<34111 for i in got['generated_token_ids']))

    def test_wrong_cache_lengths_positions_precision_and_layer_inventory_rejected(self):
        obj=instance();lm=obj.model.text_model.model;x=torch.randn(1,3,16)
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError,'positions'):lm.model(inputs_embeds=x,use_cache=True,cache_position=torch.arange(1,4))
            with self.assertRaisesRegex(ValueError,'FP32'):lm.model(inputs_embeds=x.bfloat16(),use_cache=True)
            with self.assertRaisesRegex(ValueError,'no-cache'):lm.model(inputs_embeds=x,use_cache=False)
            out=lm.model(inputs_embeds=x,use_cache=True)
            out.past_key_values.layers[1].keys=out.past_key_values.layers[1].keys[:,:,:-1]
            with self.assertRaisesRegex(ValueError,'equal lengths'):lm.model(inputs_embeds=x[:,:1],past_key_values=out.past_key_values,use_cache=True)
        wrong=native_tests.instance(layers=30).model.text_model.model
        with self.assertRaisesRegex(ValueError,'32-layer'):recurrent.enable(wrong)

    def test_production960_gate_and15_5_gqa_meta_inventory(self):
        from transformers import AutoConfig,LlamaForCausalLM
        cfg=AutoConfig.from_pretrained(native_arguments.PACKAGE/'assets/smollm2-360m',local_files_only=True);cfg.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(cfg);decoder=training.RecurrentDecoder(lm.model)
        self.assertEqual(len(decoder.layers),32)
        self.assertEqual(decoder.shared_gate.linear.weight.shape,(960,1920))
        self.assertEqual(sum(p.numel() for p in decoder.shared_gate.parameters()),1844160)
        self.assertEqual(decoder.layers[13].self_attn.k_proj.out_features,320)
        # Real FP32 gate math at the production width, not just meta shapes.
        gate=training.SharedChannelGate(960)
        with torch.no_grad():gate.linear.weight.normal_(0,.003);gate.linear.bias.fill_(.2)
        a,b=torch.randn(1,3,960),torch.randn(1,3,960)
        g=torch.sigmoid(torch.nn.functional.linear(torch.cat((a,b),-1),gate.linear.weight,gate.linear.bias))
        torch.testing.assert_close(gate(a,b),g*a+(1-g)*b,rtol=0,atol=0)

    def test_actual_schema101_three_exit_T3_equals_cached_raw_logits_no_loss_projection(self):
        from samsone356m_s2_multipass_option_logitnorm import loss
        obj=instance(cached=False);lm=obj.model.text_model.model
        reference=copy.copy(lm.model);reference.config=copy.deepcopy(reference.config)
        reference.config.use_cache=False
        recurrent.enable(lm)
        x=torch.randn(1,57,16);mask=torch.ones(1,57,dtype=torch.long)
        blocks=[];gates=[];norms=[]
        hooks=[l.register_forward_pre_hook(lambda m,v,i=i:blocks.append(i)) for i,l in enumerate(reference.layers)]
        hooks += [reference.shared_gate.register_forward_hook(lambda *_:gates.append(1)),
                  reference.norm.register_forward_hook(lambda *_:norms.append(1))]
        try:
            with torch.inference_mode(),patch.object(loss,'project',side_effect=AssertionError('eval entered LogitNorm loss')):
                t3=reference.three_exits(x,mask)[2]
                self.assertEqual(len(blocks),70);self.assertEqual(len(gates),3);self.assertEqual(len(norms),3)
                blocks.clear();gates.clear();norms.clear()
                cached=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True)
                self.assertEqual(len(blocks),56);self.assertEqual(len(gates),3);self.assertEqual(len(norms),1)
                torch.testing.assert_close(lm.lm_head(cached.last_hidden_state),lm.lm_head(t3),rtol=1e-4,atol=1e-4)
                out=runtime.cache_reference(obj,x,mask)
                self.assertTrue(out['argmax_equal'])
        finally:
            for h in hooks:h.remove()

    def test_native_prompt_context8192_no_training500_cap_no_question_EOS(self):
        with tempfile.TemporaryDirectory() as temp:
            obj=complete_tokenizer_instance(Path(temp));obj.model.text_model.model.config.max_position_embeddings=8192
            row=dict(id='long',row_index=0,prompt='long question '*450+'a) one b) two')
            got=runtime.audit_inputs(obj,None,[row])
            self.assertGreater(got['prompt_width_max'],500);self.assertEqual(got['context_limit'],8192)
            obj.model.text_model.model.config.max_position_embeddings=got['prompt_width_max']+99
            with self.assertRaises(data.adqa_data.AdmissionError):runtime.audit_inputs(obj,None,[row])


class Restoration(unittest.TestCase):
    def fixture(self,step):
        obj=native_tests.instance();wrapped=model.TrainingModel(obj.model)
        learned_gate(obj.model.text_model.model.model)
        saved=actual_payload(wrapped,step=step)
        saved['state_dict']={n:v.clone()+(.03 if model.trainable_name(n) else 0) for n,v in saved['state_dict'].items()}
        return obj,saved

    def test_both_actual_schema101_snapshots_model_only_strict_restore_and_original3epoch_recipe(self):
        for step,cursor in ((8526,[2,0]),(12789,[3,0])):
            obj,saved=self.fixture(step)
            saved.pop('optimizer');saved.pop('random_state_by_rank')
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'snapshot.ckpt';torch.save(saved,path)
                loaded=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                audit=runtime.checkpoint_contract(loaded,MODEL,step)
                result=runtime.restore_state(obj.model,loaded,MODEL)
            self.assertEqual(audit['step'],step);self.assertEqual(audit['cursor'],cursor)
            self.assertEqual(audit['geometry']['total_steps'],12789);self.assertEqual(audit['geometry']['epochs'],3)
            self.assertFalse(audit['optimizer_restored']);self.assertFalse(audit['rng_restored'])
            self.assertTrue(result['trained_gate_loaded']);self.assertFalse(result['optimizer_created'])
            self.assertIs(obj.model.text_model.embedding_layer.weight,obj.model.text_model.model.lm_head.weight)
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))

    def test_steps_cannot_substitute_each_other_or_turn_midpoint_into2epoch_training(self):
        from mizar_s3_data_prepare.io_utils import digest
        for step in registry.STEPS:
            _,saved=self.fixture(step);bad_values=[]
            for key,value in (('total_step',8526 if step==12789 else 12789),('cursor',[3,0] if step==8526 else [2,0]),
                ('epochs',2),('schema_version',2),('schema_version',102),('route','wrong'),('autocast',True),
                ('precision','bfloat16'),('contract_sha256','wrong')):
                bad_values.append({**saved,key:value})
            for change in ('epochs','radius','smoke','geometry','initialization'):
                bad={**saved,'contract':copy.deepcopy(saved['contract'])};c=bad['contract']
                if change=='epochs':c['recipe']['epochs']=2
                elif change=='radius':c['recipe']['loss']['radius']=2.3463
                elif change=='smoke':c['execution']=dict(kind='smoke',smoke_updates=2)
                elif change=='geometry':c['geometry']['total_steps']=8526
                else:c['initialization']['sha256']='wrong'
                bad['contract_sha256']=digest(c);bad_values.append(bad)
            for bad in bad_values:
                with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,MODEL,step)

    def test_invalid_tensor_frozen_alias_and_inventory_rejected(self):
        gate='audio_lm.text_model.model.model.shared_gate.linear.weight'
        for step in registry.STEPS:
            obj,saved=self.fixture(step)
            for kind in ('missing','extra','shape','dtype','nan','frozen','alias','digest','inventory'):
                bad={**saved,'state_dict':dict(saved['state_dict'])}
                if kind=='missing':bad['state_dict'].pop(gate)
                elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.ones(1)
                elif kind=='shape':bad['state_dict'][gate]=torch.ones(1)
                elif kind=='dtype':bad['state_dict'][gate]=bad['state_dict'][gate].bfloat16()
                elif kind=='nan':bad['state_dict'][gate]=torch.full_like(bad['state_dict'][gate],float('nan'))
                elif kind=='frozen':bad['state_dict']['audio_lm.sep_token']=bad['state_dict']['audio_lm.sep_token']+.1
                elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight']=bad['state_dict']['audio_lm.text_model.model.lm_head.weight']+.1
                elif kind=='inventory':bad['optimizer_inventory']=[]
                else:bad['frozen_sha256']='bad'
                with self.assertRaises(ValueError,msg=f'{step}/{kind}'):runtime.restore_state(obj.model,bad,MODEL)

    def test_construct_both_steps_never_creates_optimizer_keeps_learned_state_then_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);initial=root/'initial';initial.write_bytes(b'released constructor interface fixture')
            for step in registry.STEPS:
                _,saved=self.fixture(step);path=root/f'{step}.ckpt';torch.save(saved,path)
                args=job_args(step,'adqa','--checkpoint',str(path),'--initial-checkpoint',str(initial))
                fresh=native_tests.instance()
                with patch.object(runtime.native,'construct',return_value=(fresh,{**original_tests.MODEL,'checkpoint_sha256':contract.RELEASED_SHA256})), \
                     patch('torch.optim.AdamW',side_effect=AssertionError('model eval must not construct optimizer')):
                    obj,audit=runtime.construct(args)
                self.assertEqual(audit['s2_restore']['step'],step)
                self.assertEqual(audit['execution']['checkpoint_step'],step)
                self.assertEqual(type(obj.model.text_model.model.model),recurrent.CachedDecoder)
                self.assertEqual(audit['execution']['gate_after_logical_blocks'],[25,37,49])
                self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in obj.model.parameters()))
                self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))
                x=torch.randn(1,7,16);mask=torch.ones(1,7,dtype=torch.long)
                self.assertEqual(runtime.cache_reference(obj,x,mask)['status'],'PASS')


class Pipeline(unittest.TestCase):
    def fixture(self,folder,step,task):
        if task=='adqa':
            records=adqa_tests.fixture(folder)
            return job_args(step,task,'--dataset-dir',str(folder),'--output-dir',str(folder.parent/'out')),records
        a,records=original_tests.FullEvaluation().fixtures(folder,task)
        values=['--dataset-dir',str(folder),'--metadata-json',str(a.metadata_json),'--audio-root',str(a.audio_root),
            '--evaluation-script',str(a.evaluation_script),'--output-dir',str(folder.parent/'out'),
            '--reference-root',str(folder.parent/'reference')]
        if task=='mmau':values+=['--parquet',str(a.parquet)]
        return job_args(step,task,*values),records

    @contextlib.contextmanager
    def admitted(self,a,generator):
        stack=contextlib.ExitStack()
        if a.benchmark!='adqa':
            from samsone_stage1.dataset import helpers
            mmau,mmar=helpers()
            stack.enter_context(patch.object(mmau if a.benchmark=='mmau' else mmar,
                'audit_mmau_v051525' if a.benchmark=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
        stack.enter_context(patch.object(benchmark.environment,'check',return_value=original_tests.ENV))
        stack.enter_context(patch.object(runtime,'construct',return_value=(object(),{**original_tests.MODEL,'s2_restore':{'step':a.step,'fixture':True}})))
        stack.enter_context(patch.object(runtime,'audit_inputs',return_value={'native_prompt_sha256':'tokens'}))
        stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
        stack.enter_context(patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        with stack:yield

    def test_four_full8000_original_scorers_ADQA_v3_empty_denominators_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for target,(step,task) in registry.TARGETS.items():
                a,records=self.fixture(Path(temp)/target/'data',step,task);calls=[]
                def generate(_m,_p,prompt,**kw):
                    calls.append(prompt)
                    out=adqa_tests.raw_generation(prompt) if task=='adqa' else original_tests.generation(prompt)
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                    return out
                with self.admitted(a,generate):
                    if task!='adqa':parent_tests.reference_artifacts(a,a.reference_dir)
                    report=benchmark.run(a)
                count=registry.ROWS[task]
                self.assertEqual(report['status'],'PASS',report);self.assertEqual(report['rows_completed'],count)
                self.assertEqual(len(calls),count+1);self.assertEqual(report['checkpoint_step'],step)
                if task=='adqa':
                    self.assertEqual(report['scoring']['policy'],adqa_scoring.POLICY)
                    self.assertEqual(report['scoring']['total'],3000);self.assertEqual(report['scoring']['accuracy_percent'],60.)
                    self.assertEqual(report['empty_answers'],600);self.assertFalse(report['official_script'])
                else:
                    self.assertEqual(report['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(report['empty_answers'],250)
                rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admitted(a,lambda *x,**kw:self.fail('completed rows regenerated')):resumed=benchmark.run(a)
                self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],count)
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_ADQA13_partial_tail_resume2987_and_checkpoint_output_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'data',8526,'adqa');count=0
            def generate(_m,_p,prompt,**kw):
                nonlocal count
                if kw.get('observers',True):
                    count+=1
                    if count==14:raise RuntimeError('interruption fixture')
                out=adqa_tests.raw_generation(prompt)
                if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                return out
            with self.admitted(a,generate):first=benchmark.run(a)
            self.assertEqual(first['rows_completed'],13,first)
            with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
            calls=[]
            def finish(_m,_p,prompt,**kw):calls.append(prompt);return adqa_tests.raw_generation(prompt)
            with self.admitted(a,finish):last=benchmark.run(a)
            self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),2987)
            self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
            b=copy.copy(a);b.step=12789;b.checkpoint=registry.checkpoint(12789)
            with self.admitted(b,lambda *x,**kw:self.fail('cross-checkpoint output reused')):bad=benchmark.run(b)
            self.assertEqual(bad['status'],'FAILED');self.assertEqual(bad['failed_phase'],'claim_output')

    def test_bindings_reference_and_unmodified_ADQA_parser_edgecases(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'data',8526,'mmar')
            with self.admitted(a,None):parent_tests.reference_artifacts(a,a.reference_dir)
            for key in arguments.BINDINGS:
                bad=copy.copy(a);setattr(bad,'expected_'+key+'_sha256','changed')
                with self.admitted(bad,lambda *x,**kw:self.fail('mismatched binding generated')):result=benchmark.run(bad)
                self.assertEqual(result['status'],'FAILED');self.assertIn('changed since CPU',result['error'])
            catalog=json.loads((a.reference_dir/'input_catalog.json').read_text());catalog[0]['audio_source_sha256']='changed'
            common.write_json(a.reference_dir/'input_catalog.json',catalog)
            with self.admitted(a,None):bad=benchmark.run(a)
            self.assertEqual(bad['failed_phase'],'validate_complete_dataset')
        self.assertEqual(adqa_scoring.parse('D',['G','D','E','A#'])['choice_indices'],[1])
        self.assertEqual(adqa_scoring.parse('d)',['G','D','E','A#'])['choice_indices'],[3])
        self.assertEqual(adqa_scoring.parse('a)',['','Entered','Did not enter'])['reason'],'empty_choice_slot')
        self.assertEqual(adqa_scoring.parse('none',['None','None','Music'])['choice_indices'],[0,1])


class Entries(unittest.TestCase):
    def test_four_exact_targets_paths_protocols_single3090_and_argument_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.step,j.benchmark) for j in jobs],list(registry.TARGETS.values()))
        self.assertEqual(len({j.output_dir for j in jobs}),4)
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.step).absolute())
            self.assertIn(registry.RUN,str(j.checkpoint));self.assertIn(f'step-{j.step}',str(j.output_dir))
            self.assertEqual(arguments.protocol(j.benchmark),adqa_arguments.protocol() if j.benchmark=='adqa' else native_arguments.protocol())
            cmd=submit.command(j,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            back=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(back.step,j.step);self.assertEqual(back.checkpoint,j.checkpoint)
        for argv in (['all','--checkpoint','wrong'],['all','--output-dir','bad'],['all','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)
        with self.assertRaises(ValueError):job_args(12789,'mmau')

    def test_two_CPU_loads_shared_ADQA_once_model_release_and_independent_failure_submission(self):
        for scenario in ('pass','cpu_only','one_model_fail','both_model_fail','mmar_fail','vc_fail','token_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                loads=[];datasets=[];calls=[];models=[]
                class Shell:pass
                def load(j):
                    self.assertTrue(all(ref() is None for ref in models),'previous model still retained')
                    loads.append(j.step)
                    if scenario=='both_model_fail' or scenario=='one_model_fail' and j.step==12789:raise ValueError('bad model fixture')
                    obj=Shell();obj.step=j.step;models.append(weakref.ref(obj))
                    return obj,dict(model=dict(checkpoint_sha256=str(j.step)))
                def prepare(j):
                    datasets.append(j.benchmark)
                    if scenario=='mmar_fail' and j.benchmark=='mmar':raise ValueError('MMAR fixture failed')
                    assets=data.assets(j)
                    return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[{}]
                def text(obj,j,catalog):
                    return dict(native_prompt_sha256='mismatch' if scenario=='token_mismatch' and j.step==8526 and j.benchmark=='adqa' else 'tokens')
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in models),'vc before model release')
                    calls.append(cmd)
                    return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(eval_preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',side_effect=lambda j:{'fixture':j.benchmark}),patch.object(runtime,'audit_inputs',new=text), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(loads,[12789,8526])
                self.assertEqual(datasets.count('adqa'),0 if scenario=='both_model_fail' else 1)
                expected={'pass':4,'cpu_only':0,'one_model_fail':3,'both_model_fail':0,'mmar_fail':3,'vc_fail':4,'token_mismatch':2}[scenario]
                self.assertEqual(len(calls),expected)
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                for cmd in calls:
                    back=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(back.expected_checkpoint_sha256,str(back.step))

    def test_preview_without_ML_and_real_bash_chain_and_no_ML_CPU_rescore(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','transformers','soundfile','torchaudio'):raise RuntimeError('unexpected ML import')
sys.meta_path.insert(0,Block())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets']
runpy.run_module('samsone356m_logitnorm_multistep_eval.submit',run_name='__main__')
'''
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)}
        child=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,env=env)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),4)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            result=subprocess.run([bash,str(common.ROOT/'run_samsone356m_logitnorm_multistep_eval_3090.sh'),'all','--check-args'],
                env={**env,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1'},capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(result.stdout.splitlines()),4)
            a,_=Pipeline().fixture(folder/'data',8526,'adqa')
            with contextlib.redirect_stdout(io.StringIO()):records,audit,catalog=data.prepare(a)
            a.output_dir.mkdir()
            common.write_json(a.output_dir/'input_catalog.json',catalog)
            common.write_json(a.output_dir/'run_config.json',dict(benchmark='adqa',input_catalog_sha256=common.sha(catalog),scoring_policy=adqa_scoring.POLICY))
            rows=adqa_tests.rows_for(catalog)
            (a.output_dir/'raw_generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            script=script[:script.index("sys.argv=['submit'")]+f"sys.argv=['score','--source-output-dir',{str(a.output_dir)!r}]\nrunpy.run_module('samsone356m_logitnorm_multistep_eval.score',run_name='__main__')\n"
            child=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,env=env)
            self.assertEqual(child.returncode,0,child.stderr)
            self.assertEqual(json.loads(child.stdout)['total'],3000)

    def test_old_sources_and_entire_RM_preserved(self):
        parents=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
        for name,sha in parents.items():self.assertEqual(common.file_sha(ROOT/name),sha,name)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])


