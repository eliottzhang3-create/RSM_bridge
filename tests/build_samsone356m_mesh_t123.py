"""One-time, sequential copies for released-init two-epoch T1/T2/T3 ablations.

The generated packages are self-contained production implementations. This is
an assembly script, never run on the training server and never overwrites them.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
BASELINE='samsone356m_mesh_l14_28x2_epoch2_permute'
OPS='samsone356m_mesh_l14_28x2_e3e4_baseline'
V2B='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b'
SPEECH='samsone356m_speech_stage1_audio_last2'
NAMES={1:'samsone356m_mesh_l14_28x2_t1_whisper_last1',
       2:'samsone356m_mesh_l14_28x2_t2_loop2_lora_r8',
       3:'samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8'}
DELIVERY=CODE/'samsone356m_mesh_t123_delivery'


def write(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')


def read(parent,n):return (CODE/parent/n).read_text(encoding='utf-8')


def prepare():
    if DELIVERY.exists():return
    protected=set()
    for n in (BASELINE,OPS,V2B,SPEECH,'samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a',
              'samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c','samsone356m_joint4_v2a_init214_eval'):
        for directory in (CODE/n,CODE/(n+'_delivery')):
            if directory.exists():
                protected.update(p.relative_to(ROOT).as_posix() for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        wrapper=CODE/('run_'+n+'_3090.sh')
        if wrapper.exists():protected.add(wrapper.relative_to(ROOT).as_posix())
    capsule=CODE/'samsone356m_joint4_v2a_init214_eval/parent_sources.json'
    if capsule.exists():protected.update(json.loads(capsule.read_text(encoding='utf-8'))['files'])
    for p in ROOT.glob('tests/*samsone356m*.py'):
        if 'mesh_t123' not in p.name:protected.add(p.relative_to(ROOT).as_posix())
    raw=(ROOT/'RM.md').read_bytes()
    write(DELIVERY/'rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(protected)}),indent=2)+'\n')


def contract(t,name,schema):
    sys.path.insert(0,str(CODE));base=importlib.import_module(BASELINE+'.contract');b=importlib.import_module(V2B+'.contract')
    route=name+'_5slot_fp32_2epochs_gbs128_v1'
    peaks=dict(projector_decay=3e-5,projector_no_decay=3e-5,core_decay=5e-5,core_no_decay=5e-5,
               other_lm_decay=5e-5,other_lm_no_decay=5e-5,router=1e-4)
    if t==1:peaks.update(audio_last1_decay=5e-6,audio_last1_no_decay=5e-6)
    if t==3:peaks.update(repool_decay=2e-4,repool_no_decay=2e-4,repool_projector_decay=6e-5,repool_projector_no_decay=6e-5)
    if t in (2,3):peaks['lora']=1e-4
    decays={role:0. if role.endswith('_no_decay') or role=='router' else .01 for role in peaks}
    initial={role:1e-7 if role.startswith('audio_last1') else 1e-6 for role in peaks}
    recipe=dict(base.RECIPE,route=route,experiment_id=f'MESH_T{t}',text_epochs=[1,2],
        experiment=t,comparison='same released initialization/S2/two views/shared LR; specified intervention only',
        initialization='strict complete published Samsone356M; fresh MeSH; fresh Adam/schedule/RNG/cursor0',
        staging='complete raw-byte staging and all-rank barrier before model/probe/training',
        peak_lr_by_role=peaks,initial_lr_by_role=initial,
        adamw=dict(betas=[.9,.999],eps=1e-8,weight_decay_by_role=decays,foreach=False,fused=False),
        lora=False,acoustic=False,audio_last1=(t==1),added_parameters={1:28830,2:2064030,3:3824107}[t])
    if t==1:
        recipe.update(audio_last1_parameters=1774080,audio_unfreeze_indices=[3],audio_output_norm_trainable=False,
            trainable=base.RECIPE['trainable']+['Whisper encoder block3 including its internal norms'],
            frozen=['audio conv/positions/blocks0..2/output layer_norm/pooler eval','SEP','tied embedding/head'])
    lora=dict(rank=8,alpha=16,scaling=2.,dropout=0.,enabled_loop=1,layers=list(range(13,28)),
        targets=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj'],
        A_init='independent Kaiming in isolated CPU RNG seed1234; same T2/T3',B_init='zeros',parameters=2035200,
        base_trainable=True,scope='all sequence positions in second core pass only')
    if t in (2,3):recipe.update(lora=lora,trainable=recipe['trainable']+['Loop2 LoRA; shared base LM also trained'])
    if t==3:recipe.update(repool=b.REPOOL,trainable=recipe['trainable']+['complete V2B including independent P2 and V/O'])
    s=read(BASELINE,'contract.py')
    s=s.replace(base.ROUTE,route).replace('SCHEMA = 495',f'SCHEMA = {schema}').replace(base.STAGE,f'MESH_T{t}_RELEASED_TWO_EPOCHS')
    start=s.index('PEAKS =');end=s.index('\ndef identity(',start)
    s=s[:start]+f"EXPERIMENT = {t}\nTEXT_EPOCHS = (1,2)\nPEAKS = {peaks!r}\nDECAYS = {decays!r}\nINITIALS = {initial!r}\nLORA = {lora!r}\nREPOOL = {b.REPOOL!r}\nfrom .epoch_views import POLICY\nRECIPE = {recipe!r}\nRECIPE['text_view_policy']=POLICY\n\n"+s[end:]
    s=s.replace('return 1e-6+(peak-1e-6)*','return INITIALS[role]+(peak-INITIALS[role])*')
    s+= "\n\ndef text_epoch(epoch):\n    if type(epoch) is not int or epoch not in (0,1):raise ValueError('epoch must be0..1')\n    return TEXT_EPOCHS[epoch]\n\ndef moment_steps(completed,g,role):return completed\n"
    return s


def create(t):
    prepare();name=NAMES[t];package=CODE/name;wrapper=CODE/('run_'+name+'_3090.sh');schema=508+t
    if package.exists() or wrapper.exists():raise ValueError('destination exists: '+name)
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*'+str(schema)+r'\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema occupied')
    parent=V2B if t==3 else OPS
    for p in (CODE/parent).rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name in ('README.md','source_contract_495.json'):continue
        out=package/p.relative_to(CODE/parent);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    write(package/'contract.py',contract(t,name,schema))
    # All experiments use one identical495 two-epoch view policy. T3 retains
    # its own prompt body provenance but consumes only these two exact views.
    views=read(BASELINE,'epoch_views.py')
    views+='\n\ndef all_views(row,seal):\n    from mizar_s3_data_prepare.io_utils import digest\n    identity=dict(sample_key=row[\'sample_key\'],new_to_old=[0,1,2,3],original_gold=row[\'gold_option_index\'],new_gold=row[\'gold_option_index\'],original_metadata_sha256=digest(row),derived_metadata_sha256=digest(row),input_sha256=digest(row[\'input\']),answer_sha256=digest(row[\'answer\']))\n    return [(row,identity),permute_record(row,seal)]\n'
    # B uses epoch_views entries,495 uses epoch2. Choose the same two-entry
    # representation for all three new packages (tokens remain exactly495).
    views=views.replace("view=item['epoch2']","view=item['epoch_views'][0]")
    write(package/'epoch_views.py',views)
    data=read(V2B,'data.py') if t==3 else read(OPS,'data.py')
    if t!=3:
        data=data.replace('item=encode_record(views[2][0],text)', 'item=encode_record(views[0][0],text)')
        data=data.replace("item['epoch_views']=[encode_record(views[3][0],text)]", "item['epoch_views']=[encode_record(views[1][0],text)]")
    else:data=data.replace('view_max=[0]*4; view_longest=[0]*4','view_max=[0]*2; view_longest=[0]*2')
    data=data.replace('range(4)', 'range(2)') if 'epoch not in range(4)' in data else data
    data=data.replace('self.epoch=0','self.epoch=0')
    data=data.replace('[3,4]','[1,2]').replace('[1,2,3,4]','[1,2]').replace('historical_four_view_audit','two_view_audit')
    write(package/'data.py',data)
    # Fixed two-epoch infrastructure with owning CPU snapshots and complete staging.
    for n in ('checkpoint.py','train.py','smoke.py','preflight.py','staging.py','run.sh'):
        s=read(OPS,n).replace(OPS,name).replace('samsone356m_mesh_e3e4_baseline_',f'samsone356m_mesh_t{t}_')
        s=s.replace('E3/E4','E1/E2').replace('[MeSH-E3E4-Baseline]',f'[MeSH-T{t}]')
        s=s.replace("    if audit['source_dataset_seal']!=index['binding']['dataset_seal']:raise ValueError('source dataset differs')\n",'')
        s=s.replace('trained495 model/routers; no new parameters; exact old E1/E2; all base trainable from first update',f'published initialization; T{t}; original E1/E2; all declared parameters train from first update')
        s=s.replace('trained495 source changed','published source changed')
        if n=='train.py':
            s=s.replace('"effective_global_batch": min', '"intervention_gradients": gradients.get("intervention_gradients",{}),\n                          "effective_global_batch": min')
            if t==3:s=s.replace('"effective_global_batch": min','"repool": gradients["repool"], "repool_gradient_l2": gradients["repool_gradient_l2"],\n                          "effective_global_batch": min')
        write(package/n,s)
    # Retain native published loader with a fresh adapted decoder. P2 is copied
    # only forT3; all new LoRA values are allocated after native/RePool setup.
    s=read(V2B,'initialization.py')
    if t!=3:
        start=s.index('    core=install(');end=s.index("    if identity(path)!=before:",start)
        s=s[:start]+'    core=install(model.text_model.model)\n'+s[end:]
        s=s.replace('independent_projector_copied=True','independent_projector_copied=False').replace('repool_initialized=True','repool_initialized=False')
    if t in (2,3):s=s.replace("    if identity(path)!=before:","    from .lora import install as install_lora\n    install_lora(core)\n    if identity(path)!=before:").replace('lora_initialized=False','lora_initialized=True')
    write(package/'initialization.py',s)
    s=read(V2B,'model.py') if t==3 else read(OPS,'model.py')
    start=s.index('def build(');end=s.index('\ndef frozen_digest',start)
    s=s[:start]+'''def build(args,device):
    from .initialization import construct
    from .contract import identity
    before=identity(args.checkpoint)
    instance,audit=construct(args,device='cpu',dtype='float32')
    if identity(args.checkpoint)!=before or audit['source_identity']!=before:raise ValueError('published source changed')
    core=instance.model.text_model.model.model
    audit.update(initialization_kind='published_model_only_fresh_modules_E1_E2',source_identity=before,
        fresh_original_routers_initialized=True,source_step=0,optimizer_created=False,scheduler_loaded=False,rng_loaded=False,data_cursor_loaded=False)
    model=TrainingModel(instance.model).to(device)
    return model,instance,audit

'''+s[end:]
    s=s.replace('        if any(\'.acoustic.\' in n or \'lora_\' in n for n in self.state_dict()):\n            raise ValueError(\'baseline forbids acoustic and LoRA parameters\')\n','')
    s=s.replace("        if any('lora_' in n for n in self.state_dict()):raise ValueError('LoRA is forbidden in E3/E4 revision')\n",'')
    if t in (2,3):
        s=s.replace('        return counts','        from .lora import validate\n        validate(core)\n        return counts',1)
        s=s.replace('def parameter_role(name, param):','def parameter_role(name, param):\n    if name.endswith((\'.lora_A\',\'.lora_B\')):return \'lora\'')
    s=s.replace("    return dict(l2=float(norm)","    intervention={}\n    for label,ending in ((\'lora_A\',\'.lora_A\'),(\'lora_B\',\'.lora_B\')):\n        selected=[p.grad for n,p in model.named_parameters() if p.requires_grad and n.endswith(ending)]\n        if selected:intervention[label]=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(selected))))\n    audio=[p.grad for n,p in model.named_parameters() if p.requires_grad and n.startswith(\'audio_lm.audio_encoder.\')]\n    if audio:intervention[\'whisper_last1\']=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(audio))))\n    return dict(intervention_gradients=intervention,l2=float(norm)")
    write(package/'model.py',s)
    # All per-update roles are grouped once. T3 retains its35-cell RePool stats.
    if t==3:
        s=read(V2B,'optimization.py');start=s.index('def build_optimizer');end=s.index('def move(',start)
        ops=read(OPS,'optimization.py');start2=ops.index('def build_optimizer');end2=ops.index('def move(',start2)
        s=s[:start]+ops[start2:end2]+s[end:]
    else:s=read(OPS,'optimization.py')
    s=s.replace('all seven named groups must be nonempty','all named groups must be nonempty')
    write(package/'optimization.py',s)
    wrapper_text=(CODE/('run_'+BASELINE+'_3090.sh')).read_text(encoding='utf-8').replace(BASELINE,name)
    wrapper_text=wrapper_text.replace('samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1',name+'_5slot_fp32_2epochs_gbs128_v1')
    wrapper_text=wrapper_text.replace(name+'_5slot_fp32_2epochs_gbs128_s1lr_v1',name+'_5slot_fp32_2epochs_gbs128_v1')
    wrapper_text=wrapper_text.replace('schema=495',f'schema={schema}').replace('experiment=MESH_L14_28_EPOCH2_PERMUTE',f'experiment=MESH_T{t}')
    wrapper_text=wrapper_text.replace('s356-l14-28-e2p-',f's356-mesh-t{t}-')
    wrapper_text=wrapper_text.replace('params28830',f'T{t}_intervention declared_added_params'+str({1:28830,2:2064030,3:3824107}[t]))
    wrapper_text=wrapper_text.replace('routers1e-4;', 'routers1e-4; T1_Whisper1e-7_5e-6_5e-7 T2T3_LoRA1e-6_1e-4_1e-5 T3_RePool2e-4_P26e-5; stage_all_before_training;')
    write(wrapper,wrapper_text)
    print(json.dumps(dict(created=name,schema=schema,parent=parent)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=int,choices=(1,2,3),required=True)
    create(p.parse_args().experiment)
