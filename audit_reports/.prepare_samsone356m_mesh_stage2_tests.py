"""Copy relevant MeSH regression coverage with real sealed S2 fixture injection."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
OLD='samsone356m_mesh_l14_28x2';NEW=OLD+'_stage2'
text=(ROOT/'tests/test_samsone356m_mesh.py').read_text(encoding='utf-8')
tree=ast.parse(text)
remove={'test_v4_complete_cot_over500_no_audio_admission_and_real_wav_frontend',
    'test_published_model_only_strict_restore_before_router_install_and_wrong_source_rejection',
    'test_cpu_admission_binds_v4_context_counts_source_and_no_audio'}
lines=text.splitlines(keepends=True)
for method in sorted([n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in remove],key=lambda n:n.lineno,reverse=True):
    del lines[method.lineno-1:method.end_lineno]
text=''.join(lines).replace(OLD,NEW)
text=text.replace('samsone356m_mesh_cpu_worker','samsone356m_mesh_stage2_cpu_worker')
text=text.replace('from test_samsone_spri_stage1 import fixture,LocalDDP,collective',
    'from test_samsone_spri_stage1 import LocalDDP,collective\nfrom samsone356m_s2_training_fixture import training_fixture\n\ndef fixture(folder,rows=9):\n    f=training_fixture(folder,rows);f.filtered=f.output;return f')
text=text.replace('prod=contract.geometry(1477384)','prod=contract.geometry(272824)')
text=text.replace("(23086,1155,8)","(4264,214,56)").replace('contract.lr_at(1154,prod,role)','contract.lr_at(213,prod,role)').replace('contract.lr_at(23085,prod,role)','contract.lr_at(4263,prod,role)')
text=text.replace('lambda x:x.update(schema_version=432)','lambda x:x.update(schema_version=451)')
text=text.replace('fixture(self.folder,17)','fixture(self.folder,33)').replace('geometry(17,2,2,4)','geometry(33,2,4,4)')
text=text.replace("report['total_training_rows'],34","report['total_training_rows'],66")
text=text.replace("'samsone_356m_model_bf16.ckpt'","'model--step-23086.ckpt'")
(ROOT/'tests/test_samsone356m_mesh_stage2.py').write_text(text,encoding='utf-8',newline='\n')
worker=(ROOT/'tests/samsone356m_mesh_cpu_worker.py').read_text(encoding='utf-8').replace(OLD,NEW).replace('test_samsone356m_mesh','test_samsone356m_mesh_stage2')
(ROOT/'tests/samsone356m_mesh_stage2_cpu_worker.py').write_text(worker,encoding='utf-8',newline='\n')
validator=(ROOT/'tests/validate_samsone356m_mesh.py').read_text(encoding='utf-8').replace(OLD,NEW)
for a,b in [('test_samsone356m_mesh','test_samsone356m_mesh_stage2'),('samsone356m_mesh_cpu_worker','samsone356m_mesh_stage2_cpu_worker'),
    ('validate_samsone356m_mesh','validate_samsone356m_mesh_stage2'),('audit_reports/samsone356m_mesh_validation.json','audit_reports/samsone356m_mesh_stage2_validation.json')]:
    validator=validator.replace(a,b)
validator=validator.replace('geometry=geometry(1477384)','historical_geometry_example=geometry(272824)')
start=validator.index("        scope='");end=validator.index("',\n        production_checkpoint",start)
validator=validator[:start]+"        scope='Original MeSH47/source schema451 complete23086 model-only transfer; learned tensors/routers/tie/frozen inventory preserved with explicit published-constructor fixture; no source optimizer/scheduler/RNG restore; real sealed S2 original-recording metadata/text index with complete direct answers and8192/no500; native32/34111 tokenizer/real WAV/labels/causality/all32+six router gradients and independent memory/gradient/CE references; production960/2560/15:5 meta inventory; real two Gloo micro4/GA4/33row two epochs/one-row empty-rank tail, mid-epoch and epoch-boundary model/Adam/RNG resume; source/admission tamper rejection, longest-probe restore, raw staging, real Bash with conda-vc fixtures"+validator[end:]
(ROOT/'tests/validate_samsone356m_mesh_stage2.py').write_text(validator,encoding='utf-8',newline='\n')
print('Prepared Stage2 test/worker/validator')
