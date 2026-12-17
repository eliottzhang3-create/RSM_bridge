"""Native30 SPRI cached inference, strict schema42 restore and full5000-row pipelines."""
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from unittest.mock import patch
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone_spri_stage1_eval import arguments,registry,runtime,benchmark,submit,preflight as eval_preflight,data
from samsone_spri_stage1 import contract,model,checkpoint,moe
from samsone_eval import storage,arguments as native_arguments
from samsone356m_adqa_eval import scoring as adqa_scoring,arguments as adqa_arguments
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests
from test_samsone_s2_eval import instance_fixture
from test_samsone_s2_full_finetune import tokenizer_files,tiny_bundle as dense_bundle
ROOT=Path(__file__).resolve().parents[1]
MODEL=registry.KEY

def job_args(step,task,*extra):
    return arguments.parse(['--step',str(step),'--benchmark',task,*extra])


def instance(attention='sdpa', trained=True):
    obj=instance_fixture();lm=obj.model.text_model.model
    lm.set_attn_implementation(attention)
    moe.replace_ffns(obj.model)
    if trained:
        with torch.no_grad():
            for layer in lm.model.layers[5:25]:
                layer.mlp.router.weight.normal_(0,.15)
                for expert in layer.mlp.experts:
                    expert.down_proj.weight.normal_(0,.04)
    obj.model.eval().requires_grad_(False)
    return obj


def actual_payload(obj, initial_sha='fixture_initial_sha'):
    wrapped=model.TrainingModel(obj.model)
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(1477384),
           context_limit=obj.model.text_model.model.config.max_position_embeddings,
           initialization={'sha256':initial_sha},dataset_seal='historical_sealed_v4',code='historical_training_sha')
    from samsone_spri_stage1.optimization import build_optimizer
    optimizer=build_optimizer(wrapped,c['geometry'])
    saved=checkpoint.payload(wrapped,optimizer,c,11543,[],model.frozen_digest(wrapped))
    saved['state_dict']={n:v.detach().clone() for n,v in saved['state_dict'].items()}
    return saved


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_cached_six_steps_and_chunks_vs_full_eager_sdpa_nonzero_experts(self):
        for backend in ('eager','sdpa'):
            obj=instance(backend);lm=obj.model.text_model.model
            for length in (3,57,501):
                whole=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long);past=None
                with runtime.MaskBridge(lm) as bridge,torch.inference_mode():
                    for step in range(6):
                        query=whole if step==0 else embed
                        out=lm(inputs_embeds=query,attention_mask=mask,past_key_values=past,use_cache=True)
                        past=out.past_key_values
                        expected=lm(inputs_embeds=whole,attention_mask=mask,use_cache=False).logits[:,-1]
                        torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))
                        self.assertEqual([past.get_seq_length(i) for i in range(30)],[whole.shape[1]]*30)
                        self.assertEqual(bridge.records[-2]['query_tokens'],length if step==0 else 1)
                        embed=lm.get_input_embeddings()(expected.argmax(-1)[:,None]);whole=torch.cat((whole,embed),1)
                        mask=torch.cat((mask,torch.ones(1,1,dtype=torch.long)),1)
                    # A two-token chunk uses only its two query positions for routing.
                    chunk=torch.randn(1,2,16);seq=torch.cat((whole[:,:-1],chunk),1)
                    nextmask=torch.ones(1,seq.shape[1],dtype=torch.long)
                    out=lm(inputs_embeds=chunk,attention_mask=nextmask,past_key_values=past,use_cache=True)
                    full=lm(inputs_embeds=seq,attention_mask=nextmask,use_cache=False)
                    torch.testing.assert_close(out.logits,full.logits[:,-2:],rtol=1e-4,atol=1e-4)
                self.assertTrue(all(layer.mlp.valid_mask is None and layer.mlp.last is None for layer in lm.model.layers[5:25]))
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_public_generation_eos_cap100_multiple_questions_and_failure_cleanup(self):
        import soundfile as sf
        for eos in (True,False):
            obj=instance();lm=obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
            state={n:v.clone() for n,v in obj.model.state_dict().items()}
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'audio.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                a=runtime.generate(obj,[path],'WHAT? a) car b) train',verify_cache=True)
                b=runtime.generate(obj,[path],'WHAT? a) car b) train',observers=False)
                c=runtime.generate(obj,[path],'NEXT? a) rain b) wind')
                for key in ('prefix','generated_text','generated_token_ids','prompt_token_ids'):self.assertEqual(a[key],b[key])
                self.assertEqual(a['generated_token_ids'],[0] if eos else [3]*100)
                self.assertEqual(a['cache_reference']['status'],'PASS')
                self.assertEqual(a['audio_encoder_calls'],1)
                self.assertEqual(a['moe_forwards'][0]['query_tokens'],55)
                self.assertTrue(all(x['query_tokens']==1 and x['moe_calls']==20 for x in a['moe_forwards'][1:]))
                self.assertEqual(c['moe_forwards'][0]['past_tokens'],0)
                with patch.object(lm.model.layers[8].mlp,'forward',side_effect=RuntimeError('explicit expert failure')):
                    with self.assertRaisesRegex(RuntimeError,'explicit expert failure'):runtime.generate(obj,[path],'question')
            self.assertNotIn('generate',lm.__dict__)
            self.assertFalse(hasattr(lm.model,'_spri_eval_bridge'))
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in state.items()))
            self.assertTrue(all(layer.mlp.valid_mask is None and layer.mlp.last is None for layer in lm.model.layers[5:25]))

    def test_independent_tokenwise_dispatch_shared_and_selected_top2_reference(self):
        obj=instance();block=obj.model.text_model.model.model.layers[5].mlp
        x=torch.randn(1,11,16);mask=torch.ones(1,11,dtype=torch.bool);mask[:,7:]=False
        block.valid_mask=mask
        with torch.inference_mode():
            actual=block(x);expected=block.shared_experts(x).clone()
            for pos in range(7):
                row=x[:,pos:pos+1]
                logits=torch.nn.functional.linear(row,block.router.weight)
                probs=logits.softmax(-1);weights,experts=probs.topk(2,dim=-1,sorted=False)
                weights=weights/weights.sum(-1,keepdim=True)
                for slot in range(2):
                    expert=block.experts[int(experts[0,0,slot])]
                    gate=torch.nn.functional.linear(row,expert.gate_proj.weight)
                    up=torch.nn.functional.linear(row,expert.up_proj.weight)
                    down=torch.nn.functional.linear(torch.nn.functional.silu(gate)*up,expert.down_proj.weight)
                    expected[:,pos:pos+1]+=weights[0,0,slot]*down
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        self.assertEqual(int(block.last['tokens']),7)
        self.assertEqual(int(block.last['counts'].sum()),14)

    def test_bad_mask_positions_context_and_cache_lengths_rejected(self):
        obj=instance();lm=obj.model.text_model.model;x=torch.randn(1,3,16)
        with runtime.MaskBridge(lm),torch.inference_mode():
            for mask in (torch.ones(1,2),torch.zeros(1,3),torch.ones(2,3)):
                with self.assertRaisesRegex(ValueError,'mask/context'):lm(inputs_embeds=x,attention_mask=mask,use_cache=True)
            with self.assertRaisesRegex(ValueError,'positions'):
                lm(inputs_embeds=x,attention_mask=torch.ones(1,3),cache_position=torch.arange(1,4),use_cache=True)
            out=lm(inputs_embeds=x,attention_mask=torch.ones(1,3),use_cache=True)
            cache=out.past_key_values
            # One layer having a different history must fail, even if the first layer agrees.
            if hasattr(cache,'layers'):
                cache.layers[1].keys=cache.layers[1].keys[:,:,:-1]
                cache.layers[1].values=cache.layers[1].values[:,:,:-1]
            else:
                cache.key_cache[1]=cache.key_cache[1][:,:,:-1]
                cache.value_cache[1]=cache.value_cache[1][:,:,:-1]
            with self.assertRaises((ValueError,RuntimeError)):
                lm(inputs_embeds=x[:,:1],attention_mask=torch.ones(1,4),past_key_values=cache,use_cache=True)

    def test_causality_future_perturbation_and_native_cache_reference(self):
        obj=instance();lm=obj.model.text_model.model;x=torch.randn(1,61,16);mask=torch.ones(1,61,dtype=torch.long)
        with runtime.MaskBridge(lm),torch.inference_mode():
            whole=lm(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
            changed=x.clone();changed[:,40:]=0
            altered=lm(inputs_embeds=changed,attention_mask=mask,use_cache=False).logits
            torch.testing.assert_close(whole[:,:40],altered[:,:40],rtol=1e-4,atol=1e-4)
        self.assertEqual(runtime.cache_reference(obj,x,mask)['status'],'PASS')

    def test_full34111_tokenizer_public_generation_and_prompt_context(self):
        from samsone.inference.models import Samsone134M
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);tokens=folder/'tokens';tokenizer_files(tokens)
            _,bundle,_=dense_bundle(tokens)
            obj=Samsone134M.__new__(Samsone134M);obj.__dict__.update(vars(bundle))
            obj.device=torch.device('cpu');obj.dtype=torch.float32;obj.max_new_tokens=100
            obj.model.text_model.tokens_map={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
            obj._original_to_pruned_token_id={v:k for k,v in obj.model.text_model.tokens_map.items()}
            feat=obj.feature_extractor
            class Features(torch.nn.Module):
                def forward(self,*values):return feat(*values)
            obj.feature_extractor=Features();moe.replace_ffns(obj.model);obj.model.eval().requires_grad_(False)
            path=folder/'audio.wav';sf.write(path,torch.ones(1600).numpy()*.2,16000,subtype='PCM_16')
            out=runtime.generate(obj,[path],'Which sound? a) car b) train',verify_cache=True)
            self.assertEqual(out['cache_reference']['status'],'PASS')
            self.assertNotIn(0,out['prompt_token_ids'])
            catalog=[dict(id='long',row_index=0,prompt='sound '*510)]
            text=runtime.audit_inputs(obj,None,catalog)
            self.assertGreater(text['prompt_width_max'],500)
            obj.model.text_model.model.config.max_position_embeddings=100
            with self.assertRaisesRegex(ValueError,'context'):
                runtime.audit_inputs(obj,None,catalog)

    def test_production576_heads9_3_short_cached_numerics_and_full1536_meta_inventory(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from samsone.models.projectors import NonLinearProjector
        obj=instance_fixture()
        lm=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=32,num_hidden_layers=30,
            num_attention_heads=9,num_key_value_heads=3,vocab_size=32,tie_word_embeddings=True,use_cache=True,
            bos_token_id=0,eos_token_id=0,pad_token_id=0)).float().eval()
        obj.model.text_model.model=lm;obj.model.text_model.embedding_layer=lm.get_input_embeddings()
        obj.model.projector=NonLinearProjector(384,576)
        obj.model.sep_token=torch.nn.Parameter(torch.zeros(576))
        moe.replace_ffns(obj.model,initialize=False)
        with torch.no_grad():
            for layer in lm.model.layers[5:25]:
                layer.mlp.router.weight.normal_(0,.01)
                for expert in layer.mlp.experts:expert.down_proj.weight.normal_(0,.01)
        obj.model.eval().requires_grad_(False)
        self.assertEqual(runtime.cache_reference(obj,torch.randn(1,3,576),torch.ones(1,3,dtype=torch.long))['status'],'PASS')
        with torch.device('meta'):
            full=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=1536,num_hidden_layers=30,
                num_attention_heads=9,num_key_value_heads=3,vocab_size=34111,tie_word_embeddings=True))
            obj.model.text_model.model=full
            moe.replace_ffns(obj.model,initialize=False)
        blocks=[layer.mlp for layer in full.model.layers[5:25]]
        self.assertEqual(sum(p.numel() for block in blocks for p in block.experts.parameters()),20*4*3*576*1536)
        self.assertEqual(blocks[0].router.weight.shape,(4,576))


class Restoration(unittest.TestCase):
    def test_actual_payload_and_model_only_strict_restore(self):
        source=instance();saved=actual_payload(source)
        self.assertEqual(runtime.checkpoint_contract(saved)['step'],11543)
        target=instance(trained=False)
        with patch('torch.optim.AdamW',side_effect=AssertionError('eval cannot construct optimizer')):
            audit=runtime.restore_state(target.model,saved)
        self.assertTrue(audit['loaded_values_exact'])
        self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in target.model.state_dict().items()))

    def test_wrong_schema_route_recipe_step_cursor_geometry_and_checksum_rejected(self):
        saved=actual_payload(instance())
        for key,value in (('schema_version',41),('route','dense'),('total_step',11542),('cursor',[0,11543]),
                          ('epochs',2),('precision','bfloat16'),('stage','A'),('contract_sha256','bad')):
            with self.subTest(key=key),self.assertRaises(ValueError):runtime.checkpoint_contract(dict(saved,**{key:value}))
        for key,value in (('lb_coefficient',.002),('experts',8),('top_k',1)):
            bad=copy.deepcopy(saved);bad['contract']['recipe'][key]=value
            bad['contract_sha256']=contract.digest(bad['contract'])
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad)
        bad=copy.deepcopy(saved);bad['contract']['geometry']['rows']=925596
        bad['contract_sha256']=contract.digest(bad['contract'])
        with self.assertRaises(ValueError):runtime.checkpoint_contract(bad)

    def test_bad_state_frozen_alias_and_named_inventory_rejected(self):
        saved=actual_payload(instance());target=instance(trained=False)
        key='audio_lm.text_model.model.model.layers.5.mlp.router.weight'
        for kind in ('missing','extra','shape','dtype','nan','frozen','alias','digest','inventory'):
            bad=dict(saved,state_dict=dict(saved['state_dict']))
            if kind=='missing':bad['state_dict'].pop(key)
            elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.ones(1)
            elif kind=='shape':bad['state_dict'][key]=torch.ones(1)
            elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
            elif kind=='nan':bad['state_dict'][key]=torch.full_like(bad['state_dict'][key],float('nan'))
            elif kind=='frozen':bad['state_dict']['audio_lm.sep_token']=bad['state_dict']['audio_lm.sep_token']+.1
            elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight']=bad['state_dict']['audio_lm.text_model.model.lm_head.weight']+.1
            elif kind=='inventory':bad['optimizer_inventory']=[]
            else:bad['frozen_sha256']='bad'
            with self.subTest(kind=kind),self.assertRaises(ValueError):runtime.restore_state(target.model,bad)

    def test_construct_from_dense_without_svd_or_optimizer_or_training_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);initial=folder/'initial';initial.write_bytes(b'initial constructor interface fixture')
            saved=actual_payload(instance(),common.file_sha(initial));path=folder/'trained.ckpt';torch.save(saved,path)
            a=job_args(11543,'adqa','--checkpoint',str(path),'--initial-checkpoint',str(initial))
            fresh=instance_fixture()
            with patch.object(runtime.native,'construct',return_value=(fresh,dict(original_tests.MODEL,checkpoint_sha256=common.file_sha(initial)))),patch.object(moe,'residual_weights',side_effect=AssertionError('no eval SVD')),patch('torch.optim.AdamW',side_effect=AssertionError('no eval optimizer')):
                obj,audit=runtime.construct(a)
            self.assertEqual(audit['initial_checkpoint_sha256'],common.file_sha(initial))
            self.assertEqual(audit['s2_restore']['step'],11543)
            self.assertFalse(audit['s2_restore']['training_dataset_checked'])
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))
            self.assertTrue(all(not p.requires_grad for p in obj.model.parameters()))
            with torch.inference_mode():
                self.assertEqual(runtime.cache_reference(obj,torch.randn(1,7,16),torch.ones(1,7,dtype=torch.long))['status'],'PASS')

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
        stack.enter_context(patch.object(runtime,'construct',return_value=(object(),{**original_tests.MODEL,'checkpoint_sha256':str(a.checkpoint),'s2_restore':{'step':a.step,'fixture':True}})))
        stack.enter_context(patch.object(runtime,'audit_inputs',return_value={'native_prompt_sha256':'tokens'}))
        stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
        stack.enter_context(patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        with stack:yield

    def test_three_full5000_original_scorers_ADQA_v3_empty_denominators_and_completed_resume(self):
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
            a,_=self.fixture(Path(temp)/'data',11543,'adqa');count=0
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
            b=copy.copy(a);b.checkpoint=a.checkpoint.with_name('different.ckpt')
            with self.admitted(b,lambda *x,**kw:self.fail('cross-checkpoint output reused')):bad=benchmark.run(b)
            self.assertEqual(bad['status'],'FAILED');self.assertEqual(bad['failed_phase'],'claim_output')

    def test_bindings_reference_and_unmodified_ADQA_parser_edgecases(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'data',11543,'mmar')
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
    def test_delivery_syntax_inventory_protected_sources_and_RM_history(self):
        import ast,re
        files=[*registry.PACKAGE.glob('*.py'),ROOT/'tests/test_samsone_spri_stage1_eval.py',ROOT/'tests/validate_samsone_spri_stage1_eval.py']
        for file in files:ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        for path in (registry.PACKAGE/'run.sh',common.ROOT/'run_samsone_spri_stage1_eval_3090.sh'):
            subprocess.run([bash,'-n',str(path)],check=True)
        for block in re.findall(r'```bash\n(.*?)```',(registry.PACKAGE/'README.md').read_text(encoding='utf-8'),re.S):
            subprocess.run([bash,'-n'],input=block,text=True,check=True)
        paths=(registry.PACKAGE/'sync_files.txt').read_text().splitlines()
        self.assertEqual(len(paths),len(set(paths)))
        self.assertTrue(all((ROOT/path).is_file() for path in paths))
        ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(paths)+'\n',text=True,capture_output=True)
        self.assertEqual(ignored.returncode,1,ignored.stdout+ignored.stderr)
        for path,sha in json.loads((registry.PACKAGE/'parent_sources.json').read_text())['protected_sha256'].items():
            self.assertEqual(common.file_sha(ROOT/path),sha,path)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])

    def test_three_exact_targets_paths_protocols_single3090_and_argument_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.step,j.benchmark) for j in jobs],list(registry.TARGETS.values()))
        self.assertEqual(len({j.output_dir for j in jobs}),3)
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.step).absolute())
            self.assertIn(registry.RUN,str(j.checkpoint));self.assertIn(f'step-{j.step}',str(j.output_dir))
            self.assertEqual(arguments.protocol(j.benchmark),dict(adqa_arguments.protocol(),model='Samsone134M') if j.benchmark=='adqa' else native_arguments.protocol())
            cmd=submit.command(j,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            back=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(back.step,j.step);self.assertEqual(back.checkpoint,j.checkpoint)
        for argv in (['all','--checkpoint','wrong'],['all','--output-dir','bad'],['all','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):job_args(8526,'mmau')

    def test_one_CPU_load_release_and_independent_dataset_or_submission_failures(self):
        for scenario in ('pass','cpu_only','model_fail','mmar_fail','vc_fail'):
            with tempfile.TemporaryDirectory() as temp:
                loads=[];datasets=[];calls=[];models=[]
                class Shell:pass
                def load(j):
                    self.assertTrue(all(ref() is None for ref in models),'previous model still retained')
                    loads.append(j.step)
                    if scenario=='model_fail':raise ValueError('bad model fixture')
                    obj=Shell();obj.step=j.step;models.append(weakref.ref(obj))
                    return obj,dict(model=dict(checkpoint_sha256=str(j.step)))
                def prepare(j):
                    datasets.append(j.benchmark)
                    if scenario=='mmar_fail' and j.benchmark=='mmar':raise ValueError('MMAR fixture failed')
                    assets=data.assets(j)
                    return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[{}]
                def text(obj,j,catalog):
                    return dict(native_prompt_sha256='tokens')
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in models),'vc before model release')
                    calls.append(cmd)
                    return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(eval_preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',side_effect=lambda j:{'fixture':j.benchmark}),patch.object(runtime,'audit_inputs',new=text), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(loads,[11543])
                self.assertEqual(datasets.count('adqa'),0 if scenario=='model_fail' else 1)
                expected={'pass':3,'cpu_only':0,'model_fail':0,'mmar_fail':2,'vc_fail':3}[scenario]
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
runpy.run_module('samsone_spri_stage1_eval.submit',run_name='__main__')
'''
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)}
        child=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,env=env)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),3)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            result=subprocess.run([bash,str(common.ROOT/'run_samsone_spri_stage1_eval_3090.sh'),'all','--check-args'],
                env={**env,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1'},capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(result.stdout.splitlines()),3)
            a,_=Pipeline().fixture(folder/'data',11543,'adqa')
            with contextlib.redirect_stdout(io.StringIO()):records,audit,catalog=data.prepare(a)
            a.output_dir.mkdir()
            common.write_json(a.output_dir/'input_catalog.json',catalog)
            common.write_json(a.output_dir/'run_config.json',dict(benchmark='adqa',input_catalog_sha256=common.sha(catalog),scoring_policy=adqa_scoring.POLICY))
            rows=adqa_tests.rows_for(catalog)
            (a.output_dir/'raw_generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            script=script[:script.index("sys.argv=['submit'")]+f"sys.argv=['score','--source-output-dir',{str(a.output_dir)!r}]\nrunpy.run_module('samsone_spri_stage1_eval.score',run_name='__main__')\n"
            child=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,env=env)
            self.assertEqual(child.returncode,0,child.stderr)
            self.assertEqual(json.loads(child.stdout)['total'],3000)


def common_dataset_helpers():
    from samsone_stage1.dataset import helpers
    return helpers()

class MountAliasTests(unittest.TestCase):
    def roots(self, temp, task):
        fixture=Pipeline()
        left,_=fixture.fixture(Path(temp)/'login'/'data',11543,task)
        left.dataset_dir=Path(temp)/'login'/'data'
        # Exercise MMAU's real official-ID-file branch together with embedded
        # byte fallbacks. MMAR already resolves every file to an absolute path.
        if task=='mmau':
            shutil.copyfile(left.audio_root/'shared.wav',left.audio_root/'id-0.wav')
        right_root=Path(temp)/'compute'/'data'
        shutil.copytree(left.dataset_dir,right_root)
        right=copy.copy(left)
        for key in ('dataset_dir','metadata_json','parquet','audio_root','evaluation_script'):
            value=getattr(left,key)
            if value is not None:
                setattr(right,key,right_root/value.relative_to(left.dataset_dir))
        return left,right

    @contextlib.contextmanager
    def official_admission(self, task):
        mmau,mmar=common_dataset_helpers()
        with patch.object(mmau if task=='mmau' else mmar,
            'audit_mmau_v051525' if task=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS'}):
            yield

    def reference(self,a,catalog,folder):
        from samsone356m_eval.arguments import protocol
        a.reference_root=folder;a.reference_dir=folder/a.benchmark;a.reference_dir.mkdir(parents=True)
        key=data.official_score.prediction_key(a.evaluation_script)
        config=dict(benchmark=a.benchmark,protocol=protocol(),metadata_sha256=common.file_sha(a.metadata_json),
            scorer_sha256=common.file_sha(a.evaluation_script),prediction_key=key)
        for name,value in [('run_config.json',config),('input_catalog.json',catalog),('evaluation_report.json',
            dict(status='PASS',rows_completed=1000,official_evaluation={'status':'PASS','reported_rows':1000}))]:
            common.write_json(a.reference_dir/name,value)

    def test_real_readers_two_roots_same_hash_reference_pass_and_transient_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                left,right=self.roots(Path(temp)/task,task)
                with self.official_admission(task):
                    _,_,old=data.official_data.prepare(left)
                    self.reference(left,old,Path(temp)/task/'reference')
                    right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                    # This was the exact defect: the old reference compares
                    # content/metadata and passes, but raw absolute catalogs vary.
                    _,_,old_right=data.official_data.prepare(right)
                    self.assertNotEqual(common.sha(old),common.sha(old_right))
                    key=data.official_score.prediction_key(right.evaluation_script)
                    self.assertEqual(data.comparison.check(right,old_right,key)['status'],'PASS')
                    _,la,lc=data.prepare(left);_,ra,rc=data.prepare(right)
                    self.assertEqual(lc,rc);self.assertEqual(la['catalog_sha256'],ra['catalog_sha256'])
                    self.assertEqual(la['assets_sha256'],ra['assets_sha256'])
                    self.assertNotEqual(la['legacy_absolute_catalog_sha256'],ra['legacy_absolute_catalog_sha256'])
                    self.assertEqual(la['catalog_path_policy'],data.CATALOG_PATH_POLICY)
                    ls=next(data.iterate(left,data.official_data.official(left)[0]))
                    rs=next(data.iterate(right,data.official_data.official(right)[0]))
                    self.assertNotEqual(ls['audio']['path'],rs['audio']['path'])
                    self.assertEqual(data.describe(left,ls),data.describe(right,rs))
                    self.assertEqual(data.describe(left,ls),lc[0])
                    self.assertEqual(lc[0]['audio_path_scope'],'audio_root')

    def test_actual_mmar_cross_root_binding_generation_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            left,right=self.roots(temp,'mmar')
            with self.official_admission('mmar'):
                _,_,old=data.official_data.prepare(left)
                self.reference(left,old,Path(temp)/'reference')
                right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                _,audit,catalog=data.prepare(left)
            for a in (left,right):
                a.output_dir=Path(temp)/'same_output'
                a.expected_catalog_sha256=audit['catalog_sha256']
                a.expected_assets_sha256=audit['assets_sha256']
                a.expected_native_prompt_sha256='tokens'
                a.expected_checkpoint_sha256=str(a.checkpoint)
                a.expected_source_sha256=arguments.source_identity()
            calls=[]
            def generate(_m,_paths,prompt,**kw):
                calls.append(_paths[0]);result=original_tests.generation(prompt)
                if kw.get('verify_cache'):result['cache_reference']={'status':'PASS','fixture':True}
                return result
            with Pipeline().admitted(right,generate):result=benchmark.run(right)
            self.assertEqual(result['status'],'PASS',result)
            self.assertEqual(len(calls),1001);self.assertTrue(all(Path(p).is_relative_to(right.audio_root) for p in calls))
            raw=(right.output_dir/'raw_generations.jsonl').read_bytes()
            with Pipeline().admitted(left,lambda *x,**kw:self.fail('regenerated on alternate mount')):
                resumed=benchmark.run(left)
            self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],1000)
            self.assertEqual(raw,(left.output_dir/'raw_generations.jsonl').read_bytes())

    def test_changed_audio_or_metadata_still_fails_original_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            left,right=self.roots(temp,'mmar')
            with self.official_admission('mmar'):
                _,_,old=data.official_data.prepare(left);self.reference(left,old,Path(temp)/'reference')
                right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                audio=right.audio_root/'shared.wav';before=audio.read_bytes();audio.write_bytes(before+b'changed')
                with self.assertRaisesRegex(ValueError,'audio_source_sha256'):data.prepare(right)
                audio.write_bytes(before)
                rows=json.loads(right.metadata_json.read_text());rows[0]['question']+='changed'
                right.metadata_json.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError,'metadata_sha256'):data.prepare(right)

    def test_full_relative_path_source_kind_and_external_identity_are_preserved(self):
        a=types.SimpleNamespace(benchmark='mmar',audio_root=Path('one/audio').absolute(),dataset_dir=Path('one').absolute())
        record=dict(audio_source_kind='file',audio_path=str(a.audio_root/'nested'/'clip.wav'),audio_source_sha256='same')
        normalized=data.portable_record(a,record)
        self.assertEqual(normalized['audio_path'],'nested/clip.wav');self.assertEqual(normalized['audio_path_scope'],'audio_root')
        other=data.portable_record(a,{**record,'audio_path':str(a.audio_root/'other'/'clip.wav')})
        self.assertNotEqual(common.sha(normalized),common.sha(other))
        changed={**normalized,'audio_source_kind':'embedded_encoded_bytes'}
        self.assertNotEqual(common.sha(normalized),common.sha(changed))
        # Sharing a basename or a string prefix is never enough for containment.
        outside={**record,'audio_path':str(a.audio_root.parent/'audio_other'/'clip.wav')}
        outside=data.portable_record(a,outside)
        self.assertEqual(outside['audio_path_scope'],'dataset_dir')
        absolute=data.portable_record(a,{**record,'audio_path':str(a.dataset_dir.parent/'external'/'clip.wav')})
        self.assertEqual(absolute['audio_path_scope'],'external_absolute')
        self.assertTrue(Path(absolute['audio_path']).is_absolute())
        embedded={'audio_source_kind':'embedded_encoded_bytes','audio_source_sha256':'same'}
        self.assertEqual(data.portable_record(a,embedded),embedded)

    def test_binding_failure_reports_expected_and_actual_without_ignoring_changes(self):
        a=types.SimpleNamespace(expected_catalog_sha256='before')
        with self.assertRaisesRegex(ValueError,'expected=before, actual=after'):
            benchmark.binding_check(a,'catalog','after')


