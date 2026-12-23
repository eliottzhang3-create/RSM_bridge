"""One-time, guarded in-place revision; preserves the old four-view hash domain."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'code/RSmol/samsone356m_mesh_l14_28x2_acoustic_loop2_lora4'
DELIVERY = PACKAGE.with_name(PACKAGE.name + '_delivery')
WRAPPER = PACKAGE.parent / ('run_' + PACKAGE.name + '_3090.sh')
OLD_ROUTE = 'samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_5slot_fp32_4epochs_gbs128_two_phase_v1'
NEW_ROUTE = 'samsone356m_mesh_l14_28x2_acoustic_e3e4_5slot_fp32_2epochs_gbs128_v2'


def write(path, value):
    path.write_text(value, encoding='utf-8', newline='\n')


def main():
    destination = DELIVERY / 'revision_e3e4_before.json'
    if destination.exists():
        raise ValueError('revision snapshot already exists; do not rerun')
    paths = [p for p in PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths += [WRAPPER, *ROOT.glob('tests/*samsone356m_acoustic_loop2_lora4*.py')]
    before = dict(files={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in paths},
        original_epoch_views=(PACKAGE / 'epoch_views.py').read_text(encoding='utf-8'),
        original_contract=(PACKAGE / 'contract.py').read_text(encoding='utf-8'),
        request='Remove LoRA and phaseA; trained495 source unchanged; execute exact old views3,4 with their sample order; acoustic1e-6/8e-5/8e-6; fix CUDA checkpoint publishing.')
    write(destination, json.dumps(before, ensure_ascii=False, indent=2) + '\n')

    p = PACKAGE / 'contract.py';s = p.read_text(encoding='utf-8')
    s = s.replace(OLD_ROUTE, NEW_ROUTE).replace('SCHEMA = 500', 'SCHEMA = 501')
    s = s.replace("STAGE = 'MESH_ACOUSTIC_LOOP2_LORA_FOUR_EPOCHS'", "STAGE = 'MESH_ACOUSTIC_E3E4_DIRECT_S2'")
    s = s.replace('8, 4, 4, 4, 1234', '8, 4, 4, 2, 1234\nTEXT_EPOCHS = (3, 4)')
    start = s.index("EXTRA_ROLES=");end = s.index('from .epoch_views import POLICY', start)
    s = s[:start] + """EXTRA_ROLES=('router','acoustic_decay','acoustic_no_decay')
PEAKS={**{role:2e-5 if role.startswith('core') else 1e-5 for role in BASE_ROLES},
    'router':4e-5,'acoustic_decay':8e-5,'acoustic_no_decay':8e-5}
DECAYS={role:0. if role.endswith('_no_decay') or role=='router' else .01 for role in PEAKS}
""" + s[end:]
    s = s.replace('RECIPE = dict(acoustic=ACOUSTIC,lora=LORA,phases=PHASES,', 'RECIPE = dict(acoustic=ACOUSTIC,lora=False,text_epochs=list(TEXT_EPOCHS),')
    s = s.replace('experiment_id="ACOUSTIC_LOOP2_LORA4"', 'experiment_id="ACOUSTIC_E3E4_NO_LORA"')
    s = s.replace('added_parameters=2409054', 'added_parameters=373854')
    s = s.replace('new acoustic/second-loop LoRA; fresh optimizer/schedule/RNG/cursor; four additional epochs', 'new acoustic only; fresh optimizer/schedule/RNG/cursor; two additional epochs using exact old views3,4')
    s = s.replace("trainable=['phaseA: acoustic/LoRA/all six routers only','phaseB: add projector/all32 decoder layers/final norm']", "trainable=['from first update: projector/all32 decoder layers/final norm/all six routers/acoustic']")
    s = s.replace("schedule='independent 5% warmup+cosine per two-epoch phase; phaseA router constant; phaseB extras start5e-6'", "schedule='one two-epoch 5% warmup+cosine; all roles start1e-6 and end0.1peak'")
    s = s.replace("sampling='randperm(seed+epoch); no replacement/padding/dropped tail'", "sampling='exact old E3/E4 randperm(seed+2),randperm(seed+3); no replacement/padding/dropped tail'")
    s = s.replace('one private tmpfs for four epochs', 'one private tmpfs for both E3/E4 epochs')
    start = s.index('    phase_steps=2*steps;');end = s.index('\ndef lrs_at(', start)
    s = s[:start] + """    warm=min(math.ceil(total*.05),total-1)
    return dict(rows=rows,world_size=world,microbatch=micro,accumulation=accumulation,
        global_batch_size=batch,epochs=EPOCHS,text_epochs=list(TEXT_EPOCHS),steps_per_epoch=steps,total_steps=total,
        warmup_steps=warm,last_update_rows=rows%batch or batch,
        checkpoint_steps=sorted({*range(1000,total,1000),warm,steps,total}-{0}))

def text_epoch(epoch):
    if type(epoch) is not int or not 0<=epoch<EPOCHS:raise ValueError('training epoch must be0..1')
    return TEXT_EPOCHS[epoch]

def moment_steps(completed,g,role):
    return completed

def lr_at(completed,g,role='core_decay'):
    if type(completed) is not int or not 0<=completed<=g['total_steps']:raise ValueError('invalid LR cursor')
    index=min(completed,g['total_steps']-1)
    start=1e-6;peak=PEAKS[role];end=peak*.1
    warm=g['warmup_steps'];length=g['total_steps']
    if index<warm:return start+(peak-start)*(index/(warm-1) if warm>1 else 0.)
    progress=(index-warm+1)/(length-warm)
    return end+(peak-end)*.5*(1+math.cos(math.pi*progress))
""" + s[end:]
    write(p, s)

    p=PACKAGE/'epoch_views.py';s=p.read_text(encoding='utf-8')
    s=s.replace("POLICY=dict(version='four_epochs_legacy2_unused_gold_v1'", "LEGACY_FOUR_POLICY=dict(version='four_epochs_legacy2_unused_gold_v1'")
    s=s.replace("domain=POLICY['version']", "domain=LEGACY_FOUR_POLICY['version']")
    at=s.index('PERMUTATIONS=')
    s=s[:at]+"POLICY=dict(version='two_epochs_exact_legacy_views3_4_v1',text_epochs=[3,4],legacy=LEGACY_FOUR_POLICY,\n    sample_order='old E3/E4 randperm(seed+2),randperm(seed+3)',historical_views='derive only; not trained')\n"+s[at:]
    s=s.replace("if type(epoch) is not int or epoch not in range(4):raise ValueError('epoch must be0..3')\n    return item if epoch==0 else {**item,**item['epoch_views'][epoch-1]}", "if type(epoch) is not int or epoch not in range(2):raise ValueError('epoch must be0..1')\n    return item if epoch==0 else {**item,**item['epoch_views'][0]}")
    write(p,s)

    p=PACKAGE/'data.py';s=p.read_text(encoding='utf-8')
    s=s.replace('view_max=[0]*4; view_longest=[0]*4', 'view_max=[0]*2; view_longest=[0]*2')
    s=s.replace('                item = encode_record(row, text)\n                views=all_views(row,data[\'seal_sha256\'])\n                item[\'epoch_views\']=[encode_record(derived,text) for derived,plan in views[1:]]', "                views=all_views(row,data['seal_sha256'])\n                item=encode_record(views[2][0],text)\n                item['epoch_views']=[encode_record(views[3][0],text)]")
    s=s.replace("four_view_audit\":dict(", "historical_four_view_audit\":dict(")
    s=s.replace('"text_view_policy":POLICY,"epoch_max_sequence_tokens"', '"text_view_policy":POLICY,"executed_text_epochs":[3,4],"epoch_max_sequence_tokens"')
    s=s.replace('epoch not in range(4)', 'epoch not in range(2)')
    write(p,s)

    p=PACKAGE/'recurrent.py';s=p.read_text(encoding='utf-8')
    s=s.replace('                    from .lora import call\n                    h=call(self.layers[i],loop,lambda i=i,h=h:block(h,i))','                    h=block(h,i)')
    write(p,s)

    p=PACKAGE/'initialization.py';s=p.read_text(encoding='utf-8')
    s=s.replace('add zero-output acoustic and LoRA.', 'add zero-output acoustic only.')
    s=s.replace('    from .lora import install as install_lora\n','').replace('    install_lora(core)\n','')
    s=s.replace('acoustic_initialized=True,lora_initialized=True,','acoustic_initialized=True,lora_initialized=False,')
    write(p,s)

    p=PACKAGE/'model.py';s=p.read_text(encoding='utf-8')
    s=s.replace(" or '.lora_' in name", '')
    s=s.replace('trainable_name(name) and extra_name(name)', 'trainable_name(name)')
    s=s.replace('        self.training_phase=1\n','')
    start=s.index('    def set_phase(');end=s.index('    def audit(',start);s=s[:start]+s[end:]
    s=s.replace('trainable_name(name) and (self.training_phase==2 or extra_name(name))', 'trainable_name(name)')
    s=s.replace('        from .lora import validate\n        validate(core)\n', "        if any('lora_' in n for n in self.state_dict()):raise ValueError('LoRA is forbidden in E3/E4 revision')\n")
    s=s.replace('trained495_model_only_new_four_epochs', 'trained495_model_only_new_two_epochs_views3_4')
    s=s.replace('    model.phaseA_base_sha256=base_digest(model)\n','')
    s=s.replace("    if '.lora_' in name:return 'lora'\n", '')
    write(p,s)

    p=PACKAGE/'checkpoint.py';s=p.read_text(encoding='utf-8')
    s=s.replace('lrs_at,phase_at,moment_steps','lrs_at,moment_steps,TEXT_EPOCHS')
    at=s.index('\ndef payload(')
    s=s[:at]+"""
def cpu_snapshot(value):
    \"\"\"Detached owning snapshot: validation/save never mix live CUDA and CPU.\"\"\"
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_snapshot(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_snapshot(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_snapshot(v) for v in value)
    return value

"""+s[at:]
    s=s.replace('    return {"schema_version": SCHEMA', '    return cpu_snapshot({"schema_version": SCHEMA',1)
    s=s.replace('"frozen_sha256": frozen, "epochs": 4,\n            "phase_next_update":phase_at(step,g),"phaseA_base_sha256":model.phaseA_base_sha256,', '"frozen_sha256": frozen, "epochs": 2, "text_epochs":list(TEXT_EPOCHS),')
    s=s.replace('            "stage": STAGE}', '            "stage": STAGE})',1)
    s=s.replace('saved.get("epochs") != 4\n            or saved.get(\'phase_next_update\')!=phase_at(step,g)\n            or saved.get(\'phaseA_base_sha256\')!=model.phaseA_base_sha256', 'saved.get("epochs") != 2\n            or saved.get("text_epochs")!=list(TEXT_EPOCHS)')
    start=s.index("    if step<=g['phase_steps']:");end=s.index('    if saved.get("optimizer_inventory")',start);s=s[:start]+s[end:]
    s=s.replace('torch.equal(state[aliases[0]], state[key])', 'torch.equal(state[aliases[0]].cpu(), state[key].cpu())')
    s=s.replace('protected = {g["warmup_steps"],g[\'phase_steps\'],g[\'phase_steps\']+g[\'warmup_steps\'],g["steps_per_epoch"],g["total_steps"]}', 'protected = {g["warmup_steps"],g["steps_per_epoch"],g["total_steps"]}')
    s=s.replace('Gate/Up acquired Adam state before unfreeze', 'unexpected Adam state for inactive parameter')
    write(p,s)

    p=PACKAGE/'train.py';s=p.read_text(encoding='utf-8')
    s=s.replace('from .model import base_digest\nfrom .contract import phase_at', 'from .contract import text_epoch')
    s=s.replace('manual_seed(SEED + epoch)', 'manual_seed(SEED + text_epoch(epoch) - 1)')
    s=s.replace('        model.set_phase(phase_at(step,g))\n','')
    s=s.replace('for e in range(4)', 'for e in range(EPOCHS)')
    start=s.index('                if model.training_phase==2:');end=s.index('        epoch, offset = cursor(step, g)',start);s=s[:start]+s[end:]
    start=s.index("            next_phase=phase_at(");end=s.index('            dataset.set_epoch(current_epoch)',start);s=s[:start]+s[end:]
    s=s.replace('"policy":RECIPE["text_view_policy"]', '"text_epoch":text_epoch(current_epoch),"policy":RECIPE["text_view_policy"]')
    s=s.replace("                if model.training_phase==1 and step in g['checkpoint_steps'] and base_digest(model)!=model.phaseA_base_sha256:raise ValueError('phaseA base changed')\n",'')
    s=s.replace('"text_epoch":current_epoch+1','"text_epoch":text_epoch(current_epoch)')
    s=s.replace('                          "training_phase":model.training_phase,\n','')
    s=s.replace('wrong four-epoch horizon', 'wrong two-epoch E3/E4 horizon')
    write(p,s)

    p=PACKAGE/'preflight.py';s=p.read_text(encoding='utf-8')
    s=s.replace('[Acoustic-Loop2-LoRA4] trained495 model/routers; new acoustic/second-loop LoRA; four epochs/two phases', '[Acoustic-E3E4] trained495 model/routers; new acoustic; no LoRA; exact old E3/E4; all base trainable from first update')
    write(p,s)
    p=PACKAGE/'optimization.py';s=p.read_text(encoding='utf-8').replace('all ten named groups', 'all nine named groups');write(p,s)
    p=PACKAGE/'run.sh';s=p.read_text(encoding='utf-8').replace('r["epochs"]==4','r["epochs"]==2').replace('==4*r["dataset_rows"]','==2*r["dataset_rows"]');write(p,s)

    p=WRAPPER;s=p.read_text(encoding='utf-8').replace(OLD_ROUTE,NEW_ROUTE)
    s=s.replace('experiment=ACOUSTIC_LOOP2_LORA4 schema=500 seed=1234 text_epochs=original,legacy_uniform24,unused_gold3,unused_gold4', 'experiment=ACOUSTIC_E3E4_NO_LORA schema=501 seed=1234 text_epochs=3,4 sample_shuffle=seed+2,seed+3')
    s=s.replace('params2409054 acoustic345024 loop2_only_LoRA2035200 r8 alpha16 seven_projections', 'params373854 acoustic345024 LoRA_disabled')
    s=s.replace('epochs4', 'epochs2').replace('updates4*ceil(N/128)', 'updates2*ceil(N/128)').replace('steps=4*ceil(S2_rows/128)', 'steps=2*ceil(S2_rows/128)')
    start=s.index('phaseA epochs1-2');end=s.index('\\n\' "$DATA_DIR"', start)
    s=s[:start]+'all_trainable_from_step0; core1e-6/2e-5/2e-6 other1e-6/1e-5/1e-6 routers1e-6/4e-5/4e-6 acoustic1e-6/8e-5/8e-6; nine_named_groups; single_5pct_warmup_cosine stage_all_before_training'+s[end:]
    s=s.replace('s356-aql4-', 's356-ae34-');write(p,s)
    print('Revised production files in place; schema501; exact old views3,4; no LoRA.')


if __name__ == '__main__':main()
