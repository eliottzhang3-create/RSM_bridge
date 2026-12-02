"""Real native32 FP32 generation/restore numerics; full benchmark inputs are fixtures."""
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
common.offline();common.vendor()
from samsone356m_eval import arguments,runtime,model,comparison,submit,benchmark
from samsone_eval import data,scoring,storage,arguments as original_arguments
import test_samsone_s2_eval as parent_tests
import test_samsone_eval as original_tests

ROOT=Path(__file__).resolve().parents[1]


def instance(attention='sdpa',width=16,layers=32):
    from samsone.inference.models import Samsone356M
    from samsone.models.projectors import NonLinearProjector
    from transformers import LlamaConfig,LlamaForCausalLM
    obj=parent_tests.instance_fixture();obj.__class__=Samsone356M
    torch.manual_seed(1234)
    lm=LlamaForCausalLM(LlamaConfig(hidden_size=width,intermediate_size=32,num_hidden_layers=layers,
        num_attention_heads=15 if width==960 else 2,num_key_value_heads=5 if width==960 else 1,
        vocab_size=32,bos_token_id=0,eos_token_id=0,pad_token_id=0,tie_word_embeddings=True,use_cache=True,
        rope_theta=100000,rms_norm_eps=1e-5)).float().eval()
    lm.set_attn_implementation(attention)
    obj.model.text_model.model=lm;obj.model.text_model.embedding_layer=lm.get_input_embeddings()
    obj.model.projector=NonLinearProjector(384,width);obj.model.sep_token=torch.nn.Parameter(torch.randn(width))
    obj.model.float().eval().requires_grad_(False)
    return obj


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_native32_eager_sdpa_six_cache_steps_three_lengths_vs_full_recomputation(self):
        for backend in ('eager','sdpa'):
            obj=instance(backend);lm=obj.model.text_model.model
            for length in (3,17,55):
                whole=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long);past=None
                with torch.inference_mode():
                    for step in range(6):
                        out=lm(inputs_embeds=whole if step==0 else embed,attention_mask=mask,past_key_values=past,use_cache=True)
                        past=out.past_key_values
                        expected=lm(inputs_embeds=whole,attention_mask=mask,use_cache=False).logits[:,-1]
                        torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))
                        self.assertEqual(len(past),32);self.assertEqual([past.get_seq_length(i) for i in range(32)],[length+step]*32)
                        embed=lm.get_input_embeddings()(expected.argmax(-1)[:,None]);whole=torch.cat((whole,embed),1)
                        mask=torch.cat((mask,torch.ones(1,1,dtype=torch.long)),1)

    def test_original_public_eos100_no_eot32layers_parameter_values_and_hooks_preserved(self):
        for eos in (True,False):
            obj=instance();lm=obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
            ids={n:id(p) for n,p in obj.model.named_parameters()};before={n:v.clone() for n,v in obj.model.state_dict().items()}
            with tempfile.TemporaryDirectory() as temp:
                import soundfile as sf
                p=Path(temp)/'actual.wav';sf.write(p,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[p],'WHAT? a) one b) two',verify_cache=True)
                reference=runtime.generate(obj,[p],'WHAT? a) one b) two',observers=False)
            self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
            self.assertEqual(observed['cache_reference']['status'],'PASS');self.assertEqual(observed['cache_reference']['steps'],3)
            for k in ('prefix','prompt_token_ids','generated_token_ids','generated_text'):self.assertEqual(observed[k],reference[k])
            self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ');self.assertNotIn(0,observed['prompt_token_ids'])
            self.assertEqual(observed['checked_forwards'],1 if eos else 100);self.assertEqual(observed['audio_encoder_calls'],1)
            self.assertEqual(ids,{n:id(p) for n,p in obj.model.named_parameters()})
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in before.items()))
            self.assertEqual([l.self_attn.layer_idx for l in lm.model.layers],list(range(32)))
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_real960_width15_5_gqa_projector_and_cached_continuation(self):
        for backend in ('eager','sdpa'):
            obj=instance(backend,width=960,layers=2);lm=obj.model.text_model.model
            with torch.inference_mode():
                features=torch.randn(1,50,384);audio,mask=obj.model.projector(features,torch.ones(1,50))
                self.assertEqual(audio.shape,(1,50,960));self.assertEqual(lm.model.layers[0].self_attn.k_proj.out_features,320)
                x=torch.randn(1,3,960);out=lm(inputs_embeds=x,use_cache=True)
                embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1)[:,None])
                actual=lm(inputs_embeds=embed,past_key_values=out.past_key_values,use_cache=True).logits[:,-1]
                expected=lm(inputs_embeds=torch.cat((x,embed),1),use_cache=False).logits[:,-1]
                torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
                self.assertTrue(torch.equal(actual.argmax(-1),expected.argmax(-1)))

    def test_bf16_complete_native32_serialization_fp32_exact_and_corruption_rejection(self):
        obj=instance();source=obj.model.bfloat16()
        state={'audio_lm.'+n:v.clone() for n,v in source.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'released.ckpt';torch.save({'state_dict':state},path)
            target=instance().model;dtypes=model.load_checkpoint(target,path)
            self.assertEqual(dtypes,['torch.bfloat16'])
            self.assertTrue(all(torch.equal(v,state['audio_lm.'+n].float()) for n,v in target.state_dict().items()))
            self.assertIs(target.text_model.embedding_layer.weight,target.text_model.model.lm_head.weight)
            for kind in ('missing','shape','nan','dtype','alias','extra'):
                bad={n:v.clone() for n,v in state.items()};key='audio_lm.sep_token'
                if kind=='missing':bad.pop(key)
                elif kind=='shape':bad[key]=torch.ones(1)
                elif kind=='nan':bad[key][0]=float('nan')
                elif kind=='dtype':bad[key]=bad[key].half()
                elif kind=='alias':bad['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
                else:bad['audio_lm.extra']=torch.zeros(1)
                torch.save({'state_dict':bad},path)
                with self.assertRaises(ValueError,msg=kind):model.load_checkpoint(instance().model,path)

    def test_failed_generation_hooks_cleanup_and_wrong30layer_trace_rejected(self):
        for layers in (30,32):
            obj=instance(layers=layers);lm=obj.model.text_model.model
            with tempfile.TemporaryDirectory() as temp:
                import soundfile as sf
                p=Path(temp)/'audio.wav';sf.write(p,torch.ones(800).numpy(),16000)
                if layers==30:
                    with self.assertRaisesRegex(ValueError,'trajectory'):runtime.generate(obj,[p],'question')
                else:
                    with patch.object(lm,'forward',side_effect=RuntimeError('explicit generation failure')):
                        with self.assertRaises(RuntimeError):runtime.generate(obj,[p],'question')
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
        with self.assertRaisesRegex(ValueError,'FP32'):runtime.construct(None,dtype='bfloat16')


class Assets(unittest.TestCase):
    def test_official360_full_tokenizer_meta_model_inventory_and_not135(self):
        from transformers import AutoConfig,AutoModelForCausalLM
        a=arguments.parse(['--benchmark','mmau']);audit=model.validate_assets(a)
        self.assertEqual(audit['text_config']['hidden_size'],960);self.assertEqual(audit['text_config']['num_hidden_layers'],32)
        config=AutoConfig.from_pretrained(a.text_model_dir,local_files_only=True);config.vocab_size=34111
        with torch.device('meta'):lm=AutoModelForCausalLM.from_config(config)
        self.assertEqual(len(lm.model.layers),32);self.assertEqual(lm.model.layers[-1].mlp.up_proj.out_features,2560)
        self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
        self.assertFalse(audit['checkpoint_loaded'])
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);(p/'config.json').write_text(json.dumps(dict(config.to_dict(),hidden_size=576,num_hidden_layers=30)))
            a.text_model_dir=str(p)
            with self.assertRaisesRegex(ValueError,'360M config'):model.validate_assets(a)

    def test_complete_bpe_and_same_shape_config_changes_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for p in (arguments.PACKAGE/'assets/smollm2-360m').glob('*.json'):(folder/p.name).write_bytes(p.read_bytes())
            a=arguments.parse(['--benchmark','mmau','--text-model-dir',str(folder)])
            p=folder/'config.json';config=json.loads(p.read_text(encoding='utf-8'))
            for k,v in (('hidden_act','relu'),('rope_theta',10000),('use_cache',False),('attention_bias',True)):
                p.write_text(json.dumps({**config,k:v}),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'360M config'):model.validate_assets(a)
            p.write_text(json.dumps(config),encoding='utf-8')
            p=folder/'tokenizer.json';value=json.loads(p.read_text(encoding='utf-8'))
            value['model']['merges'][0],value['model']['merges'][1]=value['model']['merges'][1],value['model']['merges'][0]
            p.write_text(json.dumps(value),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'complete tokenizer BPE'):model.validate_assets(a)
class Pipeline(unittest.TestCase):
    def test_cross_model_comparison_accepts_distinct_checkpoint_rejects_protocol_prompt_audio_and_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'comparison','released356m','mmar')
            with self.admitted(a,lambda *x,**kw:self.fail('comparison must not generate')):
                _,catalog,key=parent_tests.reference_artifacts(a,a.reference_dir,model_initial='different_134m_checkpoint')
                result=comparison.check(a,catalog,key)
                self.assertFalse(result['checkpoint_equality_required']);self.assertFalse(result['prefix_equality_required'])
                self.assertEqual(result['reference_checkpoint_sha256_recorded'],'different_134m_checkpoint')
                config_path=a.reference_dir/'run_config.json';original=json.loads(config_path.read_text(encoding='utf-8'))
                for field,value in (('protocol',arguments.protocol()),('metadata_sha256','wrong'),('scorer_sha256','wrong')):
                    common.write_json(config_path,{**original,field:value})
                    with self.assertRaises(ValueError):comparison.check(a,catalog,key)
                common.write_json(config_path,original)
                for field in ('audio_source_sha256','prompt','choices','id'):
                    changed=copy.deepcopy(catalog);changed[0][field]='different'
                    with self.assertRaisesRegex(ValueError,'row0'):comparison.check(a,changed,key)
                (a.reference_dir/'evaluation_report.json').unlink()
                with self.assertRaises(FileNotFoundError):comparison.check(a,catalog,key)

    def fixture(self,folder,name,task):
        old,records=original_tests.FullEvaluation().fixtures(folder,task)
        a=arguments.parse(['--benchmark',task,'--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
            '--evaluation-script',str(old.evaluation_script),'--output-dir',str(folder/'late_out'),'--reference-root',str(folder/'reference'),
            *(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return a,records

    @contextlib.contextmanager
    def admitted(self,a,generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers();module,method=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        audit=dict(original_tests.MODEL)
        real_sha=common.file_sha
        with patch.object(module,method,return_value={'status':'PASS','fixture':True}),patch.object(benchmark.environment,'check',return_value=original_tests.ENV),\
             patch.object(benchmark.runtime,'construct',return_value=(object(),audit)),patch.object(benchmark.runtime,'generate',side_effect=generate),\
             contextlib.redirect_stdout(io.StringIO()),patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}):yield

    def test_both_full1000_original_scorers_input_comparison_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in ('released356m',):
                for task in ('mmau','mmar'):
                    a,records=self.fixture(Path(temp)/name/task,name,task);calls=[]
                    def generate(_m,_p,prompt,observers=True,verify_cache=False):
                        calls.append(prompt);out=original_tests.generation(prompt)
                        if verify_cache:out['cache_reference']={'status':'PASS'}
                        return out
                    with self.admitted(a,generate):
                        parent_tests.reference_artifacts(a,a.reference_dir);result=benchmark.run(a)
                    self.assertEqual(result['status'],'PASS',result);self.assertEqual(len(calls),1001)
                    self.assertEqual(result['rows_completed'],1000);self.assertEqual(result['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(result['official_evaluation']['total_accuracy_percent'],25.)
                    rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                    self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                    self.assertEqual(sum(not r['generation']['generated_text'] for r in rows),250)
                    self.assertTrue(result['comparison']['prompt_order_audio_content_equal'])
                    if task=='mmar':self.assertIn('b)  c) blue',rows[0]['sample']['prompt'])
                    raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(a,lambda *x,**k:self.fail('completed rows regenerated')):again=benchmark.run(a)
                    self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],1000)
                    self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_both_tasks_interruption13_then987_partial_backup_and_reference_change_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                name='released356m'
                a,_=self.fixture(Path(temp)/name/task,name,task);count=0
                def generate(_m,_p,prompt,observers=True,verify_cache=False):
                    nonlocal count
                    if observers:
                        count+=1
                        if count==14:raise RuntimeError('explicit fixture interruption')
                    out=original_tests.generation(prompt)
                    if verify_cache:out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):
                    parent_tests.reference_artifacts(a,a.reference_dir);first=benchmark.run(a)
                self.assertEqual(first['status'],'FAILED');self.assertEqual(first['rows_completed'],13)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(_m,_p,prompt,**kw):calls.append(prompt);return original_tests.generation(prompt)
                with self.admitted(a,finish):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),987)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                old=json.loads((a.reference_dir/'input_catalog.json').read_text(encoding='utf-8'));old[0]['audio_source_sha256']='different'
                common.write_json(a.reference_dir/'input_catalog.json',old)
                with self.admitted(a,lambda *x,**kw:self.fail('reference mismatch generated')):bad=benchmark.run(a)
                self.assertEqual(bad['failed_phase'],'compare_original_evaluation')


class EntryTests(unittest.TestCase):
    def test_two_exact356_checkpoint_single3090_and_only_protocol_model_differs(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([j.benchmark for j in jobs],['mmau','mmar'])
        self.assertEqual(len({str(j.output_dir) for j in jobs}),2)
        p=arguments.protocol();old=original_arguments.protocol('float32')
        self.assertEqual({k for k in p if p[k]!=old[k]},{'model'})
        for job in jobs:
            self.assertEqual(job.checkpoint.name,'samsone_356m_model_bf16.ckpt')
            self.assertIn('samsone356m_eval_fp32_v1',str(job.output_dir));self.assertEqual(job.dtype,'float32')
            self.assertEqual(Path(job.text_model_dir),arguments.PACKAGE/'assets/smollm2-360m')
            cmd=submit.command(job,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            self.assertEqual(arguments.parse(shlex.split(cmd[-1])[3:]).checkpoint,job.checkpoint)
        for argv in (['all','--dtype','bfloat16'],['all','--output-dir','/bad'],['all','--preflight-only','--check-args']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)
        with self.assertRaises(ValueError):arguments.parse(['--benchmark','mmau','--output-dir',str(jobs[0].reference_root)])

    def test_cpu_once_failure_zero_vc_and_independent_task_failure(self):
        for scenario in ('pass','cpu_fail','one_vc_fail','comparison_fail','cpu_only'):
            with tempfile.TemporaryDirectory() as temp:
                calls=[]
                def vc(*a,**kw):
                    calls.append(a);return types.SimpleNamespace(returncode=1 if scenario=='one_vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(submit.preflight,'check',return_value={'status':'FAILED' if scenario=='cpu_fail' else 'READY_FOR_GPU'}) as pre,\
                     patch.object(submit.data,'prepare',return_value=([],{},[])),\
                     patch.object(submit.scoring,'prediction_key',return_value='model_output'),\
                     patch.object(submit.comparison,'check',return_value={'status':'PASS'},
                                  side_effect=ValueError('mismatch') if scenario=='comparison_fail' else None),\
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(pre.call_count,1);self.assertEqual(len(calls),0 if scenario in ('cpu_fail','comparison_fail','cpu_only') else 2)
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)

    def test_real_bash_entry_preview_help_quoted_paths_existing_environment(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            r=subprocess.run([str(bash),str(common.ROOT/'run_samsone356m_eval_3090.sh'),'all','--check-args',
                '--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);rows=[json.loads(line) for line in r.stdout.splitlines()]
            self.assertEqual(len(rows),2)
            self.assertTrue(all('space root' in r['binding']['output_dir'] for r in rows))
            for mode in ('env','benchmark','submit'):
                r=subprocess.run([str(bash),str(arguments.PACKAGE/'run.sh'),mode,'--help'],env=env,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)

    def test_tracing_model_assets_and_old_evaluation_sources_unchanged(self):
        import hashlib
        guard=json.loads((arguments.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
        for name,sha in guard['files'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha,name)
        self.assertEqual((arguments.PACKAGE/'model.py').read_bytes(),(common.ROOT/'samsone356m_tracing/model.py').read_bytes())
        for p in (arguments.PACKAGE/'assets/smollm2-360m').glob('*.json'):
            self.assertEqual(p.read_bytes(),(common.ROOT/'samsone356m_tracing/assets/smollm2-360m'/p.name).read_bytes())


