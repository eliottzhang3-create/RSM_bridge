"""One-time adaptation of existing T123 coverage to504 model-only T3/T4."""
from pathlib import Path
import re
from revise_samsone356m_mesh_t34_v2a import ROOT,NAMES,DELIVERY


def main():
    target=ROOT/'tests/test_samsone356m_mesh_t34.py'
    if target.exists():raise ValueError('test already exists')
    s=(ROOT/'tests/test_samsone356m_mesh_t123.py').read_text(encoding='utf-8')
    s=s.replace('from build_samsone356m_mesh_t123 import ROOT,CODE,NAMES,DELIVERY,BASELINE,V2B',
        "from revise_samsone356m_mesh_t34_v2a import ROOT,CODE,NAMES,DELIVERY,SOURCE,V2A\nBASELINE='samsone356m_mesh_l14_28x2_epoch2_permute'\nsource_c=importlib.import_module(SOURCE+'.contract')\nsource_r=importlib.import_module(SOURCE+'.recurrent')\nsource_m=importlib.import_module(SOURCE+'.model')")
    s=s.replace('if t!=1:', 'if t==3:').replace('EXPERIMENT==1','EXPERIMENT==4').replace('EXPERIMENT!=1','EXPERIMENT==3')
    s=s.replace("'tests/samsone356m_mesh_t123_cpu_worker.py'","'tests/samsone356m_mesh_t34_cpu_worker.py'")
    s=s.replace("{1:9,2:8,3:12}","{3:12,4:13}").replace("{1:28830,2:2064030,3:3824107}","{3:3529195,4:1493995}")
    s=s.replace("self.assertIn('v2b',audit['repool'])","self.assertIn('v2a',audit['repool'])")
    s=s.replace("test_samsone356m_repool_joint4_v2b import independent_reference","test_samsone356m_repool_joint4_v2a import independent_reference")
    s=s.replace('if EXPERIMENT==3:from test_samsone356m_repool_joint4_v2a', 'if EXPERIMENT in (3,4):from test_samsone356m_repool_joint4_v2a')
    # Both variants retain RePool and its provenance/Audio-only assertions.
    s=s.replace("if EXPERIMENT==3:b['audio_valid_samples']", "if EXPERIMENT in (3,4):b['audio_valid_samples']")
    s=s.replace("        if EXPERIMENT==3:\n            support=", "        if EXPERIMENT in (3,4):\n            support=")
    s=s.replace("        if EXPERIMENT==3:\n            core=w.audio_lm", "        if EXPERIMENT in (3,4):\n            core=w.audio_lm")
    s=s.replace("            if EXPERIMENT==3:self.assertEqual(sum(row['repool']", "            if EXPERIMENT in (3,4):self.assertEqual(sum(row['repool']")
    s=s.replace("            if EXPERIMENT==3:\n                core.repool", "            if EXPERIMENT in (3,4):\n                core.repool")
    s=s.replace("        if EXPERIMENT==3:\n            raw=", "        if EXPERIMENT in (3,4):\n            raw=")
    s=s.replace(' if EXPERIMENT==3 else torch.zeros_like(x2)',' if EXPERIMENT in (3,4) else torch.zeros_like(x2)')
    s=s.replace('        if EXPERIMENT==3:params.append(raw)','        if EXPERIMENT in (3,4):params.append(raw)')
    start=s.index('def published_fixture(');end=s.index('\ndef update(',start)
    s=s[:start]+'''def trained_fixture(text,path,native=None,dataset_seal='explicit504_fixture'):
    native=native if native is not None else native_bundle(text)[0]
    native.float();source_r.install(native.text_model.model,native.projector)
    wrapped=source_m.TrainingModel(native)
    with torch.no_grad():
        for n,p in wrapped.named_parameters():
            if p.requires_grad:p.add_(.006 if '.repool.projector2.' in n else .002)
        for r in native.text_model.model.model.routers.values():r.weight.normal_(0,.003)
        native.text_model.model.model.repool.gamma_logit.fill_(-1.41)
    spec=contract.SOURCE_CONTRACT
    bind=dict(recipe=spec['recipe'],code=spec['code'],geometry=spec['geometry'],
        initialization=dict(sha256=spec['published_sha256']),dataset_seal=dataset_seal)
    saved=dict(schema_version=spec['schema'],route=spec['route'],stage=spec['stage'],total_step=214,
        contract=bind,contract_sha256=contract.digest(bind),cursor=spec['cursor'],training_phase=spec['training_phase'],
        scheduler=spec['scheduler'],epochs=4,text_epochs=[1,2,3,4],precision='float32',autocast=False,grad_scaler=None,
        state_dict={n:v.detach().clone() for n,v in wrapped.state_dict().items()},frozen_sha256=source_m.frozen_digest(wrapped),
        optimizer={'explicit_ignored_source_Adam':True},random_state_by_rank=['explicit_ignored_rng'])
    torch.save(saved,path);return saved


def constructor(args,**kw):
    native,instance,audit=native_bundle(args.text_model_dir);audit.update(initialization.load_checkpoint(native,args.checkpoint))
    return instance,audit


def build_fixture_bundle(text,path):
    with patch.object(initialization,'construct',side_effect=constructor):
        return model.build(SimpleNamespace(checkpoint=path,text_model_dir=str(text)),torch.device('cpu'))

'''+s[end:]
    s=s.replace("path=self.folder/'published.ckpt';source=published_fixture(self.text,path)\n        self.enterContext(patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']))", "path=self.folder/'source504.ckpt';source=trained_fixture(self.text,path,dataset_seal=records.seal['binding']['dataset_seal'])")
    start=s.index('    def test_published_initialization_');end=s.index('    def test_two_views_',start)
    s=s[:start]+'''    def test_source504_inheritance_new12_initial_parity_and_no_VO(self):
        f,index,records,path,saved,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model
        for n,v in saved['state_dict'].items():equal(v,w.state_dict()[n])
        allowed={'audio_lm.text_model.model.model.repool.'+n for n in ('fusion_scale','window_gate_scale','window_gate_bias')}
        if EXPERIMENT==3:allowed.update(n for n in w.state_dict() if n.endswith(('.lora_A','.lora_B')))
        self.assertEqual(set(w.state_dict())-set(saved['state_dict']),allowed)
        for n in ('fusion_scale','window_gate_scale','window_gate_bias'):
            self.assertEqual(int(getattr(core.repool,n).count_nonzero()),0)
        self.assertFalse(hasattr(core.repool,'v'));self.assertFalse(hasattr(core.repool,'o'))
        self.assertFalse(torch.equal(w.audio_lm.projector.linear1.weight,core.repool.projector2.linear1.weight))
        self.assertFalse({p.data_ptr() for p in w.audio_lm.projector.parameters()}&{p.data_ptr() for p in core.repool.projector2.parameters()})
        native,_,_=native_bundle(self.text);native.float();source_r.install(native.text_model.model,native.projector)
        reference=source_m.TrainingModel(native);reference.load_state_dict(saved['state_dict'],strict=True)
        b=data.collate([dataset[0],dataset[1]],self.tokenizer);core.audit_mode=True
        ref_f=importlib.import_module(SOURCE+'.frontend');right=ref_f.prepare_inputs(reference.audio_lm,b)
        own=frontend.prepare_inputs(w.audio_lm,b)
        a=w.audio_lm.text_model.model(**own);z=reference.audio_lm.text_model.model(**right)
        torch.testing.assert_close(a.logits,z.logits,rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(a.loss,z.loss,rtol=3e-6,atol=3e-6)
        self.assertEqual(core.last_layer_trace,contract.TRACE);self.assertEqual(core.last_final_norm_calls,1)
        audit=core.repool.last_audit;real=audit['counts']>0
        torch.testing.assert_close(audit['window_gate'][real],torch.ones_like(audit['window_gate'][real]),rtol=1e-6,atol=1e-6)
        if EXPERIMENT==3:self.assertTrue(all(int(p.count_nonzero())==0 for n,p in core.named_parameters() if n.endswith('.lora_B')))

'''+s[end:]
    s=s.replace("v2=importlib.import_module(V2B+'.contract')","v2=source_c")
    s=s.replace("        self.assertFalse(cfg['model_audit']['optimizer_loaded']);self.assertFalse(cfg['model_audit']['rng_loaded'])\n        native,_,_=native_bundle(self.text)\n        with patch.object(contract,'PUBLISHED_SHA256','bad'),self.assertRaises(ValueError):initialization.load_checkpoint(native,path)","        self.assertFalse(cfg['model_audit']['optimizer_loaded']);self.assertFalse(cfg['model_audit']['rng_loaded'])\n        self.assertEqual(cfg['model_audit']['source_step'],214)\n        native,_,_=native_bundle(self.text);bad=copy.deepcopy(saved);bad['schema_version']=505\n        broken=self.folder/'bad.ckpt';torch.save(bad,broken)\n        with self.assertRaises(ValueError):initialization.load_checkpoint(native,broken)")
    s=s.replace("self.assertIn(f'experiment=MESH_T{EXPERIMENT}',r.stdout)","self.assertIn(f'experiment=MESH_T{EXPERIMENT}_V2A_INIT504_STEP214',r.stdout)")
    s=s.replace("path=self.folder/'real-published.ckpt';saved=published_fixture(self.text,path,native)","path=self.folder/'real-source504.ckpt';saved=trained_fixture(self.text,path,native)")
    s=s.replace("with patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']),patch.object(native_lm", "with patch.object(native_lm")
    s=s.replace("        if EXPERIMENT==3:\n            m=importlib.import_module(NAME+'.repool')", "        if EXPERIMENT in (3,4):\n            m=importlib.import_module(NAME+'.repool')")
    s=s.replace('),1760077)', '),1465165)')
    s=s.replace("peer=importlib.import_module(NAMES[5-EXPERIMENT]+'.lora')","peer=importlib.import_module('samsone356m_mesh_l14_28x2_t2_loop2_lora_r8.lora')")
    target.write_text(s,encoding='utf-8',newline='\n')
    worker=(ROOT/'tests/samsone356m_mesh_t123_cpu_worker.py').read_text(encoding='utf-8').replace('test_samsone356m_mesh_t123','test_samsone356m_mesh_t34')
    (ROOT/'tests/samsone356m_mesh_t34_cpu_worker.py').write_text(worker,encoding='utf-8',newline='\n')
    print('created adaptedT34 test and Gloo worker')


if __name__=='__main__':main()
