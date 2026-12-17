"""Create only the isolated 356M MeSH route from protected local parents."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'code/RSmol'
NAME = 'samsone356m_mesh_l14_28x2'
DEST = CODE / NAME
assert not DEST.exists(), DEST

parents = set()
for package in ('samsone_spri_nonloop_baseline', 'samsone356m_s2_full_finetune',
                'samsone356m_s2_l14_25x3_concat_gate', 'samsone356m_speech_stage2_cot'):
    parents.update(p for p in (CODE/package).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for package in ('samsone_stage1', 'samsone_spri_stage1_manifest_merge',
                'samsone_spri_stage1_manifest_filter', 'samsone_spri_stage1_data_prepare',
                'samsone_s2_data_prepare', 'mizar_s3_data_prepare'):
    parents.update(p for p in (CODE/package).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
parents.add(CODE/'recursive_model_5_10x2_5_mesh.py')
parents.add(CODE/'run_samsone_spri_nonloop_baseline_3090.sh')
protected = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(parents)}
DEST.mkdir()
def put(name, text):
    (DEST/name).write_text(text.replace('\r\n','\n'), encoding='utf-8', newline='\n')
def copy(package, name):
    put(name, (CODE/package/name).read_text(encoding='utf-8'))
for name in ('__init__.py','data.py','native_text.py','native_preprocessing.py',
             'native_template.json','native_sources.json','staging.py','checkpoint.py','smoke.py','run.sh'):
    copy('samsone_spri_nonloop_baseline',name)
for name in ('initialization.py','train.py','model.py','preflight.py','upstream_assets.json'):
    copy('samsone356m_s2_full_finetune',name)
shutil.copytree(CODE/'samsone356m_s2_full_finetune/assets', DEST/'assets', ignore=shutil.ignore_patterns('__pycache__'))
put('parent_sources.json', json.dumps({'description':'Read-only source and shared dependency byte protection', 'files':protected},ensure_ascii=False,indent=2)+'\n')
for name in ('staging.py','run.sh'):
    put(name,(DEST/name).read_text().replace('samsone_spri_nonloop_baseline', NAME)
        .replace('samsone_spri_nonloop_', 'samsone356m_mesh_'))
# Keep initialization.py byte-for-byte equivalent, including its complete 360M asset validation.
assert (DEST/'initialization.py').read_text() == (CODE/'samsone356m_s2_full_finetune/initialization.py').read_text()
put('checkpoint.py',(DEST/'checkpoint.py').read_text().replace('"NONLOOP"','"MESH"')
    .replace('checkpoint nonloop continuation stage differs','checkpoint MeSH stage differs'))

train=(DEST/'train.py').read_text()
start=train.index('def optimizer_update(')
end=train.index('\ndef epoch_order(',start)
train=train[:start]+'from .optimization import optimizer_update, set_lrs\n\n'+train[end:]
train=train.replace('identity, load_sealed, lr_at, write_json)', 'identity, load_sealed, lr_at, lrs_at, write_json)')
train=train.replace('used_lr = lr_at(step, g)', 'used_lr = lrs_at(step, g)')
train=train.replace('any(group["lr"] != used_lr for group in optimizer.param_groups)',
                    'any(group["lr"] != used_lr[group["role"]] for group in optimizer.param_groups)')
train=train.replace('loss, gradients = optimizer_update(', 'loss, gradients, routing = optimizer_update(')
train=train.replace('for group in optimizer.param_groups:\n                    group["lr"] = lr_at(step, g)', 'set_lrs(optimizer, step, g)')
train=train.replace('"lr_next": lr_at(step, g), "gradient_l2": gradients["l2"],',
    '"lr_next": lrs_at(step, g), "gradient_l2": gradients["l2"],\n                          "gradient_after_clip_l2": gradients["after_clip_l2"], "routing": routing,')
train=train.replace('complete_epoch_coverage', 'complete_all_epochs_coverage')
train=train.replace('wrong three-epoch horizon', 'wrong two-epoch horizon')
train=train.replace('fixed 8-GPU/micro2/GA4 recipe','fixed 8-GPU/micro4/GA4 recipe')
train=train.replace('        # The shared offline constructor deliberately seeds all models alike.',
    '        if model.context_limit != contract["context_limit"] or model.context_limit != records.seal["binding"]["context_limit"]:\n            raise ValueError("model/index context mismatch")\n        # The shared offline constructor deliberately seeds all models alike.')
anchor='        epoch, offset = cursor(step, g)'
train=train.replace(anchor, '''        if device.type == "cuda":
            if not config.get("resume_checkpoint"):
                from .smoke import node_smoke
                smoke_result = node_smoke(ddp, dataset, tokenizer, g, device, collective)
                collective("publish GPU smoke", lambda: write_json(run/"node_smoke.json",
                    {"status": "PASS", "contract_sha256": digest(contract), **smoke_result}) if rank == 0 else None)
            else:
                def verify_smoke():
                    if rank == 0:
                        saved_smoke = json.loads((run/"node_smoke.json").read_text())
                        if saved_smoke["status"] != "PASS" or saved_smoke["contract_sha256"] != digest(contract):
                            raise ValueError("resume requires matching prior GPU two-update smoke")
                collective("prior GPU smoke", verify_smoke)
'''+anchor)
put('train.py',train)
launcher=(CODE/'run_samsone_spri_nonloop_baseline_3090.sh').read_text()
launcher=launcher.replace('samsone_spri_nonloop_baseline',NAME).replace('samsone134m_spri4_nonloop_full_cot_fp32_2epochs_gbs128_lb0p01_v1','samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1')
launcher=launcher.replace('CHECKPOINT="'+ '/hpc_stor03/sjtu_home/jinwei.zhang' , 'CHECKPOINT="'+ '/hpc_stor03/sjtu_home/jinwei.zhang')
lines=launcher.splitlines()
lines=[x for x in lines if not x.startswith(('INITIAL=','INIT_CACHE=')) and '--initial-checkpoint)' not in x and '--initialization-cache-root)' not in x]
launcher='\n'.join(lines)+'\n'
launcher=launcher.replace('CHECKPOINT="$BASE/outputs/RSmol/samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2/formal_20261217_012050081194372/formal/checkpoints/model--step-11543.ckpt"',
    'CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"')
launcher=launcher.replace('TEXT_DIR="$BASE/models/SmolLM2"','TEXT_DIR="$SCRIPT_DIR/'+NAME+'/assets/smollm2-360m"')
launcher=launcher.replace(' [--initial-checkpoint RELEASED]','').replace(' [--initialization-cache-root DIR]','').replace('--checkpoint STAGE1_FINAL','--checkpoint RELEASED_356M')
launcher=launcher.replace('--initial-checkpoint "$INITIAL" ','')
launcher=launcher.replace('--initialization-cache-root "$INIT_CACHE" --job-memory-gib "$MEMORY_GIB")','--job-memory-gib "$MEMORY_GIB")')
launcher=launcher.replace('Samsone134M SPRI4 L6-25 shared1 routed4 top2 FP32 dropout0 nonloop30 epochs2 GBS128 micro4 GA4 full_v4 updates23086 warmup1155 all_trainable_update1 lb1e-2 z1e-4 native_context_no_truncation clip1',
    'Samsone356M MeSH L14-28x2 physical32 logical47 slots5 routers6 params28830 FP32 dropout0 epochs2 GBS128 micro4 GA4 full_v4 updates23086 warmup1155 microbatch_mean_CE context8192 no_truncation clip1')
launcher=launcher.replace('LR peaks backbone1e-5 expert4e-5 router8e-5','LR peaks projector3e-5 LM5e-5 routers1e-4; all initial1e-6 final0.1peak')
launcher=launcher.replace('samsone-spri4-nonloop-', 's356-mesh-')
(CODE/('run_'+NAME+'_3090.sh')).write_text(launcher,encoding='utf-8',newline='\n')
print('Created',DEST,'protected',len(protected),'existing files')
