"""Real native32/56-slot concat gate numerics; production assets remain remote."""
import contextlib
import copy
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
from samsone356m_s2_concat_gate_eval import arguments, registry, recurrent, runtime, benchmark, submit, comparison
from samsone356m_s2_l14_25x3_concat_gate import contract, model, checkpoint, preflight, recurrent as training
from samsone356m_eval import arguments as native_arguments
from samsone_eval import storage
import test_samsone356m_eval as native_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle, tokenizer_files

ROOT=Path(__file__).resolve().parents[1]
MODEL='l14_25x3_concat_gate'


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


def actual_payload(wrapped,init_sha='initial356'):
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(272824),
           initialization={'sha256':init_sha},dataset_seal='historical_sealed_s2',code='historical_training_sha')
    optimizer=preflight.build_optimizer(wrapped,c['geometry'])
    return checkpoint.payload(wrapped,optimizer,c,12789,[],model.frozen_digest(wrapped))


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


class Restoration(unittest.TestCase):
    def fixture(self):
        obj=native_tests.instance();wrapped=model.TrainingModel(obj.model)
        learned_gate(obj.model.text_model.model.model)
        saved=actual_payload(wrapped)
        saved['state_dict']={n:v.clone()+(.03 if model.trainable_name(n) else 0) for n,v in saved['state_dict'].items()}
        return obj,saved

    def test_actual_schema2_serialization_restores_all_learned_values_frozen_aliases_and_no_optimizer(self):
        obj,saved=self.fixture()
        saved.pop('optimizer');saved.pop('random_state_by_rank')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'final.ckpt';torch.save(saved,path)
            loaded=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            audit=runtime.checkpoint_contract(loaded,MODEL);result=runtime.restore_state(obj.model,loaded,MODEL)
        self.assertEqual(audit['step'],12789);self.assertEqual(audit['cursor'],[3,0]);self.assertFalse(audit['optimizer_restored'])
        self.assertFalse(audit['training_sha_gate']);self.assertEqual(audit['training_code_recorded'],'historical_training_sha')
        self.assertTrue(result['trained_gate_loaded'])
        self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))
        self.assertIs(obj.model.text_model.embedding_layer.weight,obj.model.text_model.model.lm_head.weight)

    def test_wrong_schema_route_cursor_recipe_schedule_checksum_and_geometry_rejected(self):
        from mizar_s3_data_prepare.io_utils import digest
        _,saved=self.fixture();variants=[]
        for key,value in (('schema_version',1),('schema_version',3),('route','other'),('total_step',12788),('cursor',[2,0]),('autocast',True),('precision','bfloat16'),('contract_sha256','wrong')):
            variants.append({**saved,key:value})
        for field,value in (('physical_layers',30),('training_data_format','merged'),('projector_dropout',0)):
            bad={**saved,'contract':copy.deepcopy(saved['contract'])};bad['contract']['recipe'][field]=value;bad['contract_sha256']=digest(bad['contract']);variants.append(bad)
        for field,value in (('passes',2),('gate_first_pass',False),('gate_scope','text_only'),('schedule_zero_based',list(range(32)))):
            bad={**saved,'contract':copy.deepcopy(saved['contract'])};bad['contract']['recipe']['recurrence'][field]=value;bad['contract_sha256']=digest(bad['contract']);variants.append(bad)
        bad={**saved,'contract':copy.deepcopy(saved['contract'])};bad['contract']['geometry']['rows']=1;bad['contract_sha256']=digest(bad['contract']);variants.append(bad)
        for bad in variants:
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,MODEL)

    def test_missing_gate_extra_shape_dtype_nan_frozen_alias_and_digest_rejected(self):
        obj,saved=self.fixture();gate='audio_lm.text_model.model.model.shared_gate.linear.weight'
        for kind in ('missing','extra','shape','dtype','nan','frozen','alias','digest'):
            bad={**saved,'state_dict':dict(saved['state_dict'])}
            if kind=='missing':bad['state_dict'].pop(gate)
            elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.zeros(1)
            elif kind=='shape':bad['state_dict'][gate]=torch.ones(1)
            elif kind=='dtype':bad['state_dict'][gate]=bad['state_dict'][gate].bfloat16()
            elif kind=='nan':bad['state_dict'][gate]=torch.full_like(bad['state_dict'][gate],float('nan'))
            elif kind=='frozen':bad['state_dict']['audio_lm.sep_token']=bad['state_dict']['audio_lm.sep_token']+.1
            elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight']=bad['state_dict']['audio_lm.text_model.model.lm_head.weight']+.1
            else:bad['frozen_sha256']='wrong'
            with self.assertRaises(ValueError,msg=kind):runtime.restore_state(obj.model,bad,MODEL)

    def test_construct_installs_once_loads_gate_then_enables_cache_and_rejects_initialization(self):
        from mizar_s3_data_prepare.io_utils import digest
        initial=native_tests.instance();obj,saved=self.fixture()
        saved.pop('optimizer');saved.pop('random_state_by_rank')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'final.ckpt';torch.save(saved,path)
            args=arguments.parse(['--benchmark','mmau','--checkpoint',str(path)])
            with patch.object(runtime.native,'construct',return_value=(initial,{**original_tests.MODEL,'checkpoint_sha256':'initial356'})):
                loaded,audit=runtime.construct(args)
            self.assertEqual(audit['logical_layers'],56);self.assertEqual(audit['execution']['gate_after_logical_blocks'],[25,37,49])
            self.assertEqual(type(loaded.model.text_model.model.model),recurrent.CachedDecoder)
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in loaded.model.state_dict().items()))
            self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in loaded.model.parameters()))
            self.assertTrue(all(not m.training for m in loaded.model.modules()))
            saved['contract']['initialization']['sha256']='different';saved['contract_sha256']=digest(saved['contract']);torch.save(saved,path)
            with patch.object(runtime.native,'construct',return_value=(native_tests.instance(),{**original_tests.MODEL,'checkpoint_sha256':'initial356'})):
                with self.assertRaisesRegex(ValueError,'initialization differs'):runtime.construct(args)
        with self.assertRaisesRegex(ValueError,'FP32'):runtime.construct(None,dtype='bfloat16')


class Pipeline(unittest.TestCase):
    def fixture(self,folder,task):
        old,records=original_tests.FullEvaluation().fixtures(folder,task)
        a=arguments.parse(['--benchmark',task,'--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
            '--evaluation-script',str(old.evaluation_script),'--output-dir',str(folder/'new_out'),'--reference-root',str(folder/'reference'),
            *(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return a,records

    @contextlib.contextmanager
    def admitted(self,a,generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers();module,method=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        with patch.object(module,method,return_value={'status':'PASS','fixture':True}),\
             patch.object(benchmark.environment,'check',return_value=original_tests.ENV),\
             patch.object(benchmark.runtime,'construct',return_value=(object(),dict(original_tests.MODEL))),\
             patch.object(benchmark.runtime,'generate',side_effect=generate),\
             contextlib.redirect_stdout(io.StringIO()),patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}):yield

    def test_two_full1000_original_scorers_raw_text_empty_denominator_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                a,records=self.fixture(Path(temp)/task,task);calls=[]
                def generate(_m,_p,prompt,observers=True,verify_cache=False):
                    calls.append(prompt);out=original_tests.generation(prompt)
                    if verify_cache:out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):
                    parent_tests.reference_artifacts(a,a.reference_dir);report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report);self.assertEqual(len(calls),1001)
                self.assertEqual(report['official_evaluation']['reported_rows'],1000);self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                self.assertEqual(report['empty_answers'],250)
                rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                if task=='mmar':self.assertIn('b)  c) blue',rows[0]['sample']['prompt'])
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admitted(a,lambda *args,**kw:self.fail('completed rows regenerated')):again=benchmark.run(a)
                self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],1000)
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_two_tasks_interruption13_then987_partial_backup_reference_and_protocol_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                a,_=self.fixture(Path(temp)/task,task);count=0
                def generate(_m,_p,prompt,observers=True,verify_cache=False):
                    nonlocal count
                    if observers:
                        count+=1
                        if count==14:raise RuntimeError('fixture interruption')
                    out=original_tests.generation(prompt)
                    if verify_cache:out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):
                    parent_tests.reference_artifacts(a,a.reference_dir)
                    config=a.reference_dir/'run_config.json';c=json.loads(config.read_text());c['protocol']=native_arguments.protocol();common.write_json(config,c)
                    first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],13,first)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(_m,_p,prompt,**kw):calls.append(prompt);return original_tests.generation(prompt)
                with self.admitted(a,finish):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),987)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                # Changed reference audio or settings must block all inference/scoring.
                old=json.loads((a.reference_dir/'input_catalog.json').read_text());old[0]['audio_source_sha256']='changed'
                common.write_json(a.reference_dir/'input_catalog.json',old)
                with self.admitted(a,finish):bad=benchmark.run(a)
                self.assertEqual(bad['failed_phase'],'compare_original_evaluation')
                c['protocol']['max_new_tokens']=512;common.write_json(config,c)
                with self.admitted(a,finish):bad=benchmark.run(a)
                self.assertIn('protocol differs',bad['error'])


class Entries(unittest.TestCase):
    def test_two_exact_run_registrations_protocol_resources_and_command_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),2);self.assertEqual([j.benchmark for j in jobs],['mmau','mmar'])
        self.assertEqual(len({str(j.output_dir) for j in jobs}),2)
        self.assertEqual(arguments.protocol(),native_arguments.protocol())
        for j in jobs:
            self.assertEqual(j.model,MODEL);self.assertEqual(j.checkpoint,registry.checkpoint(MODEL).absolute())
            self.assertIn('formal_20261204_162009193873395',str(j.checkpoint));self.assertEqual(j.checkpoint.name,'model--step-12789.ckpt')
            self.assertEqual(Path(j.text_model_dir),native_arguments.PACKAGE/'assets/smollm2-360m')
            cmd=submit.command(j,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            loaded=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(loaded.output_dir,j.output_dir);self.assertEqual(loaded.checkpoint,j.checkpoint)
        for argv in (['all','--output-dir','/bad'],['all','--dtype','bfloat16'],['all','--preflight-only','--check-args']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)
        # A genuinely named .ckptt file can be supplied explicitly without guessing.
        explicit=arguments.parse(['--benchmark','mmau','--checkpoint','/actual/model.ckptt'])
        self.assertEqual(explicit.checkpoint.name,'model.ckptt')

    def test_cpu_once_failure_zero_vc_partial_vc_failure_and_preflight_only(self):
        for scenario in ('pass','cpu_fail','vc_fail','comparison_fail','cpu_only'):
            with tempfile.TemporaryDirectory() as temp:
                calls=[]
                def vc(*args,**kw):
                    calls.append(args);return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(submit.preflight,'check',return_value={'status':'FAILED' if scenario=='cpu_fail' else 'READY_FOR_GPU'}) as pre,\
                     patch.object(submit.data,'prepare',return_value=([],{},[])),\
                     patch.object(submit.scoring,'prediction_key',return_value='model_output'),\
                     patch.object(submit.comparison,'check',return_value={'status':'PASS'},side_effect=ValueError('different') if scenario=='comparison_fail' else None),\
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(pre.call_count,1);self.assertEqual(len(calls),0 if scenario in ('cpu_fail','comparison_fail','cpu_only') else 2)
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)

    def test_bash_actual_entry_preview_help_and_quoted_paths(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            child=subprocess.run([str(bash),str(common.ROOT/'run_samsone356m_s2_concat_gate_eval_3090.sh'),'all','--check-args',
                '--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);rows=[json.loads(line) for line in child.stdout.splitlines()]
            self.assertEqual(len(rows),2);self.assertTrue(all('space root' in row['binding']['output_dir'] for row in rows))
            for mode in ('env','benchmark','submit'):
                child=subprocess.run([str(bash),str(registry.PACKAGE/'run.sh'),mode,'--help'],env=env,capture_output=True,text=True)
                self.assertEqual(child.returncode,0,child.stderr)

    def test_parents_unchanged_and_fresh_preview_without_torch_or_assets(self):
        import hashlib
        guard=json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
        for name,sha in guard.items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha,name)
        script="""import importlib.abc,runpy,sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='torch' or fullname.startswith('torch.'):
            raise RuntimeError('preview attempted to import Torch')
sys.meta_path.insert(0,BlockTorch())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_preview_assets']
runpy.run_module('samsone356m_s2_concat_gate_eval.submit',run_name='__main__')
"""
        child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),2)


if __name__=='__main__':unittest.main()
