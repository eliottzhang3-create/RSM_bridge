"""Publish validated Stage2 delivery and prepend RM without changing old bytes."""
from pathlib import Path
import ast
import hashlib
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_mesh_l14_28x2_stage2.contract import code_identity,geometry
PACKAGE=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2_stage2'
SOURCE=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2'
report=json.loads((ROOT/'audit_reports/samsone356m_mesh_stage2_validation.json').read_text(encoding='utf-8'))
assert report['status']=='PASS_LOCAL_CPU' and report['tests']==17 and report['skipped']==0
assert report['code_identity']==code_identity()
for n,h in report['source_raw_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
parents=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in parents.items())
exact=['initialization.py','recurrent.py','optimization.py','smoke.py','native_text.py','native_preprocessing.py']
assert all((SOURCE/n).read_bytes()==(PACKAGE/n).read_bytes() for n in exact)
body=(PACKAGE/'README.md').read_text(encoding='utf-8')
body+=f"\n最终本地验收 **{report['tests']}/{report['tests']}通过，0跳过**，含交付检查{report['seconds']}秒；测试期源码稳定、{len(parents)}份保护文件不变。\n"
body+='来源迁移测试逐tensor及前向一致、学得router不重置、新optimizer为空；双Gloo micro4/GA4从明确合成Stage1完成合同的已训练小模型开始，\n'
body+='33行S2两轮含单真实样本空rank尾批，轮内和轮边界恢复时模型/五组AdamW/RNG精确一致，续训在FP32容差内一致。\n'
body+='本地小音频模块/发布构造/合成来源完成合同/conda-vc均为明确夹具，未读生产checkpoint/音频或跑CUDA/NCCL。\n'
body+='沙箱拒绝读取现有torchaudio依赖后，经本次命令批准仅在本地沙箱外离线测试，未安装联网或提交生产GPU。\n'
(PACKAGE/'README.md').write_text(body,encoding='utf-8',newline='\n')
rm=ROOT/'RM.md';old=rm.read_bytes()
heading='## 2026-12-18：交付Samsone356M MeSH Stage2，从原版最终23086模型初始化并以S2训练两轮'
entry=f'''
用户指定原版五槽MeSH最终/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt，仅模型初始化，改用data/Mizar/s2_samsone_paths_filtered_v2，其他同Stage1；Projector1e-6→1e-5→1e-6、LM32/FinalNorm1e-6→2e-5→2e-6、routers1e-6→4e-5→4e-6。只读计划明确2epochs/8×micro4×GA4后用户授权复制隔离实施及交付命令。新增code/RSmol/samsone356m_mesh_l14_28x2_stage2与run_samsone356m_mesh_l14_28x2_stage2_3090.sh，复制原版MeSH训练设施、旧356M S2 reader并新增严格来源迁移。245份原版/激进MeSH、非循环baseline、旧356M/Speech/共享依赖原字节保护见parent_sources.json。仍Windows本地核心代码→用户GitHub→远程Linux权重数据执行，无子agent、依赖安装联网、自动Git暂存commitpush或实际生产GPU提交。

stage1_source严格核原版route/schema451/MESH/step23086/cursor[2,0]/2epochs、原recipe/1477384行geometry/context8192/contract自身checksum/发布初始化SHA/完成scheduler metadata，完整模型state键shape/FP32有限值/绑定head别名/冻结值及五组具名库存。先用原发布356M（默认models/Samsone/samsone_356m_model_bf16.ckpt、SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8）构造原生/安装同MeSH，再strict覆盖Stage1完整已学state、逐值重核；Projector/LM32/FinalNorm/六router weight和bias全部继承，不重置零weight或原版/激进bias，发布仅构造与冻结参照。原checkpoint torch.load载荷仍有I/O，但不构造来源optimizer、不安装来源moments/scheduler/RNG/游标、不扫描Stage1数据；新Stage2 step0/新AdamW/schedule/seed。CPU与节点绑定来源/发布bytes-SHA；--checkpoint为默认已指定Stage1，--base-checkpoint为发布参照。

模型仍原生32×960/FF2560/15:5GQA/34111绑定词表，物理32/逻辑47、L1–13→共享L14–28两遍→L29–32→FinalNorm/head一次，五槽forward内m0=Prelude前完整多模态embeddings/其余零、五槽加性可写。pre query/value为Prelude输出、loop query为对应Core输入/write value为Core输出，第二次写后read_final入Coda，28830MeSH参数完整学得值继承；无新增adapter、LoRA、norm或中间loss，完整反传/noKV/noactivationcheckpoint/原RoPE。initialization/recurrent/optimization/smoke/native_text/native_preprocessing六文件与原版母本字节相同。

数据为samsone_s2_original_recording_paths_filtered_v2：train.json原S2完整直接答案、selection/TSV/map/audio_audit的seal、原序/覆盖/来源标签原样核验，按sample_key用封存原录音路径，AVQA旧chunk只溯源。复用原S2 verifier check_audio=False，仅metadata完整覆盖，不在CPU stat/open/hash/decode音频或重做时长审计；节点staging核封存文件stat，训练按需SoundFileFP32→每声道16k→mono/首30右补480000→Whisper50。完整原生lowercase/ASCII/prune/精确 answer: 、SEP/audio50/SEP/prompt/完整直接答案/EOS0，PAD与EOS0用mask区分、仅目标/EOS监督。独立索引绑定8192实际context，max_tokens=None，不携旧S2的500限制/截断/筛选或重准备manifest。

固定2epochs/8GPU×micro4×GA4=GBS128/seed1234，每轮randperm(seed+epoch)无放回/补齐/丢尾或跨轮拼尾，S2实际行数动态推导ceil(N/128)每轮、2轮total、ceil5%warmup。若历史N272824仍成立，则2132更新每轮/4264总更新/214warmup/尾56（每rank7=micro4+3、实际GA2）/545648曝光；不把N当筛选配额或沿用Stage123086日程。loss同Stage1各rank-local micro有效目标token均值→实际micro与活跃rank均值，空rank零loss占位不计曝光/router统计，最终出口CE一次无辅助项。FP32/noAMP/noTF32/noScaler/dropout0，冻结Whisper/pooler eval、SEP和绑定embed-head；Projector/LM32含FinalNorm/六routers首步全训练。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，Projector/LM矩阵WD.01，Norm-bias及routersWD0；五具名组独立新LR，连续两轮5%linearwarmup+cosine不重启，GA/DDP后globalclip1，非有限失败。

shared-first后台原字节staging复用，独立/dev/shm/samsone356m_mesh_stage2_<token>两轮一份、原字节+32GiB余量/源前后stat/目标size/owner清理，全部完成后optimizer边界全rank切换，退出先停回收producer/解码线程再清本私有目录。同作业最长S2样本actualmicro4/GA4两临时更新覆盖Adam moments后精确恢复参数/RNG丢临时optimizer，不消费正式步；OOM不自动改batch/精度或截断。原pdgpu3090/8GPU64CPU256G单节点/镜像/mellow_c8204d8/Transformers4.54.1保持。

独立route samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/schema454/MESH_STAGE2，完整模型含已学router/五组具名Adam moments/nextLR/epoch游标/每rank Python-NumPy-CPU-CUDA RNG和Stage1/发布/数据代码环境合同。每1000及warmup/轮边界/最终保存，三关键点+最近2普通保留；N272824时保存214/1000/2000/2132/3000/4000/4264。只Stage2原outer最新未完成同合同snapshot恢复，拒来源451/其他route/错组moment-LR。CPU绑定resume bytes/SHA，节点加载前后重核，metrics备份回退、不reset参数或router。日志每update CE/实际GBS/五LR/clip前后norm/六router有效token概率熵/读取模式；两轮精确覆盖/动态total/2N曝光/冻结保持/最后完整checkpoint逐值重读与training_report PASS/TRAINING_PASS才完成。

最终{report['tests']}/{report['tests']}本地离线CPU/Gloo通过、0skip，入口{report['seconds']}秒，源码稳定、245保护文件不变。真实小native32/34111训练后来源tensor使用明确合成最终23086完成合同，核原schema451 validator通过后测试Stage2 strict模型-only来源迁移/全部tensor和前向逐值继承/六router已学weight-bias不reset/新optimizer为空/来源RNG不恢复及错误schema-route-partial-freeze-tie-inventory拒绝；发布构造为明确夹具，不称实际生产23086checkpoint已核。真实封存S2准备→map/完整文本索引、原录音不用旧chunk、真实WAV及完整tokenizer、直接答案>500完整监督及8192超限阻断、47轨迹/因果/labels/全部层与router梯度；独立五槽query公式/全梯度与micro均值参考、生产960/2560/15:5 meta库存；双Gloo micro4/GA4从该已训练来源初始化，33行两轮含单真实样本空rank尾批、轮内及轮边界恢复模型/五组Adam/RNG精确一致且续训FP32容差一致；最长探针精确恢复、staging/owner、真实Bash预览/CPU失败零提交/一次八卡提交/失败清理。音频encoder/features/合成完成合同/发布构造/conda-vc为明确夹具，未读用户生产checkpoint/音频或运行CUDA-NCCL显存吞吐收敛；沙箱拒绝现有torchaudio读取后经本次命令批准仅本地沙箱外离线测试，无依赖安装联网。README/sync_files及audit_reports/samsone356m_mesh_stage2_{{validation,delivery}}.json交付。

用户本地按新包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_3090.sh --check-args，再同入口不带check，CPU完整准入后一次八卡vc提交。--preflight-only可只CPU，首次不传--resume-checkpoint（指定Stage1已为默认--checkpoint）；中断只传本Stage2outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal、code/RSmol/log/samsone356m_mesh_l14_28x2_stage2及index_cache。此条前插保留写入前最新RM全部原字节。

'''
assert not old.startswith(heading.encode('utf-8')),'already finalized'
assert rm.read_bytes()==old
rm.write_bytes((heading+'\n\n'+entry.lstrip()).encode('utf-8')+old)
assert rm.read_bytes().endswith(old)
entries=set((PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines())
entries.update(['RM.md','audit_reports/samsone356m_mesh_stage2_validation.json','audit_reports/samsone356m_mesh_stage2_delivery.json'])
(PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
delivery=dict(status='PASS_DELIVERY',code_identity=code_identity(),validated_source_unchanged=True,
    tests=report['tests'],skipped=report['skipped'],protected_files=len(parents),protected_changed=[],
    exact_parent_runtime_files=exact,sync_paths=len(entries),rm_prepend_only=True,previous_rm_sha256=hashlib.sha256(old).hexdigest(),
    source_checkpoint='original MeSH schema451/final23086 model-only; all learned routers inherited',
    historical_geometry_example=geometry(272824),
    remote_command='bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_3090.sh',
    production_execution='NOT_RUN',production_checkpoint_audio='REMOTE_ONLY_NOT_READ',git_commit_push='NOT_RUN')
(ROOT/'audit_reports/samsone356m_mesh_stage2_delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
assert all((ROOT/n).is_file() for n in entries)
ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True)
assert ignored.returncode==1 and not ignored.stdout,ignored.stdout
for p in [*PACKAGE.glob('*.py'),*(ROOT/'tests'/n for n in ('test_samsone356m_mesh_stage2.py',
    'samsone356m_mesh_stage2_cpu_worker.py','validate_samsone356m_mesh_stage2.py'))]:
    ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    assert all(line.rstrip()==line for line in p.read_text(encoding='utf-8').splitlines()),p
assert report['code_identity']==code_identity()
print(json.dumps(delivery,ensure_ascii=False))
