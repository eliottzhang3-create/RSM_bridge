"""Copy useful Stage2 regression checks; preserve original routes/tests."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
MESH='samsone356m_mesh_l14_28x2_stage2';NEW='samsone356m_nonloop_baseline_stage2'
text=(ROOT/'tests/test_samsone356m_mesh_stage2.py').read_text(encoding='utf-8')
tree=ast.parse(text)
remove={'test_independent_five_slot_equations_queries_and_full_gradients',
    'test_install_preserves_all_values_parameter_objects_and_exact_router_initialization',
    'test_production960_meta_inventory_only28830_new_parameters',
    'test_native_labels_causality_all32_and_router_gradients_frozen_roles'}
lines=text.splitlines(keepends=True)
for method in sorted([n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in remove],key=lambda n:n.lineno,reverse=True):
    del lines[method.lineno-1:method.end_lineno]
text=''.join(lines).replace(MESH,NEW)
text=text.replace('samsone356m_mesh_stage2_cpu_worker','samsone356m_nonloop_stage2_cpu_worker')
text=text.replace('contract,model,recurrent,data,optimization','contract,model,data,optimization')
text=text.replace('    recurrent.install(native.text_model.model)\n','')
text=text.replace('from samsone356m_mesh_l14_28x2 import checkpoint as pc,contract as parent,optimization as po,model as pm',
    'from samsone356m_nonloop_baseline import checkpoint as pc,contract as parent,optimization as po,model as pm')
text=text.replace('from test_samsone356m_mesh import tiny_bundle as source_bundle','from test_samsone356m_nonloop import tiny_bundle as source_bundle')
text=text.replace("transfer['learned_routers_inherited']","transfer['native32_state_inherited']")
start=text.index('        for name,r in destination.audio_lm.text_model.model.model.routers.items():')
end=text.index('        opt=optimization.build_optimizer(destination',start)
text=text[:start]+text[end:]
text=text.replace("'.routers.read_0.weight'","'.model.layers.13.self_attn.q_proj.weight'")
text=text.replace('lambda v:v.update(schema_version=453)','lambda v:v.update(schema_version=451)')
text=text.replace('loss,_,routes=local_update','loss,_=local_update')
start=text.index('        self.assertEqual(set(routes),set(contract.ROUTER_INIT_BIAS))')
end=text.index('        prod=contract.geometry',start)
text=text[:start]+text[end:]
text=text.replace('self.assertEqual(len(opt.param_groups),5)','self.assertEqual(len(opt.param_groups),4)')
text=text.replace('physical32 logical47 slots5 routers6 params28830','physical32 logical32 new_params0')
(ROOT/'tests/test_samsone356m_nonloop_stage2.py').write_text(text,encoding='utf-8',newline='\n')
worker=(ROOT/'tests/samsone356m_mesh_stage2_cpu_worker.py').read_text(encoding='utf-8')
worker=worker.replace(MESH,NEW).replace('test_samsone356m_mesh_stage2','test_samsone356m_nonloop_stage2')
worker=worker.replace('loss,_,routing=optimization.optimizer_update','loss,_=optimization.optimizer_update')
start=worker.index('                expected_tokens=sum(')
end=worker.index("        train.collective('independent",start)
worker=worker[:start]+worker[end:]
(ROOT/'tests/samsone356m_nonloop_stage2_cpu_worker.py').write_text(worker,encoding='utf-8',newline='\n')
validator=(ROOT/'tests/validate_samsone356m_mesh_stage2.py').read_text(encoding='utf-8')
validator=validator.replace(MESH,NEW).replace('samsone356m_mesh_stage2','samsone356m_nonloop_stage2')
start=validator.index("        scope='");end=validator.index("',\n        production_checkpoint",start)
validator=validator[:start]+"        scope='Native32 baseline/source schema452 complete23086 model-only transfer; all learned projector/LM/norm values and frozen/tied inventory preserved with explicit published-constructor fixture; source RNG/optimizer/schedule not installed; matched MeSH Stage2 S2 text/index/sampling/geometry/all-update LR-WD; no added parameters and direct native forward identity; real sealed S2 original-recording maps/full direct answers/context8192/no500; full tokenizer/real WAV/labels/causality/all32 gradients; native960/2560/15:5 meta inventory; independent microbatch-mean reference; two real Gloo micro4/GA4/33row two epochs/one-row empty-rank tail, mid-epoch and epoch-boundary complete model/Adam/RNG resume; source/admission rejection, longest-probe restore, raw staging and real Bash with conda-vc fixtures"+validator[end:]
(ROOT/'tests/validate_samsone356m_nonloop_stage2.py').write_text(validator,encoding='utf-8',newline='\n')
for name in ('test_samsone356m_nonloop_stage2.py','samsone356m_nonloop_stage2_cpu_worker.py','validate_samsone356m_nonloop_stage2.py'):
    ast.parse((ROOT/'tests'/name).read_text(encoding='utf-8'),feature_version=(3,10))
print('Prepared baseline Stage2 test/worker/validator')
