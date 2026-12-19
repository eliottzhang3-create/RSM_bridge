"""Finalize validated baseline Stage2 evidence and prepend the current RM atomically in scope."""
from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_nonloop_baseline_stage2.contract import code_identity,geometry
PACKAGE=ROOT/'code/RSmol/samsone356m_nonloop_baseline_stage2'
BASELINE=ROOT/'code/RSmol/samsone356m_nonloop_baseline'
MESH=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2_stage2'
report=json.loads((ROOT/'audit_reports/samsone356m_nonloop_stage2_validation.json').read_text(encoding='utf-8'))
assert report['status']=='PASS_LOCAL_CPU' and report['tests']==17 and report['skipped']==0
assert report['code_identity']==code_identity()
for n,h in report['source_raw_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
parents=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in parents.items())
exact=['initialization.py','optimization.py','smoke.py','native_text.py','native_preprocessing.py']
assert all((BASELINE/n).read_bytes()==(PACKAGE/n).read_bytes() for n in exact)
assert (PACKAGE/'data.py').read_bytes()==(MESH/'data.py').read_bytes()
body=(PACKAGE/'README.md').read_text(encoding='utf-8')
body+=f"\n最终本地验收 **{report['tests']}/{report['tests']}通过，0跳过**，含交付检查{report['seconds']}秒；源码测试期稳定、{len(parents)}份保护文件不变。\n"
body+='真实双Gloo使用micro4/GA4、已训练小宽原生baseline来源初始化、33行S2两轮含单真实样本空rank尾批，\n'
body+='轮内和轮边界恢复时模型/四组AdamW/RNG精确一致，继续训练在FP32容差内一致。\n'
body+='来源完成23086元数据/发布构造/小音频模块/conda-vc均是明确夹具，未读远程生产checkpoint/音频或执行CUDA/NCCL。\n'
body+='沙箱拒绝读取现有torchaudio依赖后，经本次命令批准仅在本地沙箱外离线验证；未安装联网或提交生产GPU。\n'
(PACKAGE/'README.md').write_text(body,encoding='utf-8',newline='\n')
rm=ROOT/'RM.md';old=rm.read_bytes()
heading=f"## {datetime.now():%Y-%m-%d}：交付Samsone356M原生baseline Stage2，从baseline最终23086初始化并与MeSH Stage2对齐"
entry=f'''
用户指定原生baseline Stage1最终/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/formal_20261218_125241320883722/formal/checkpoints/model--step-23086.ckpt，要求同MeSH第二阶段；只读计划确认2epochs/8GPU×micro4×GA4、相同S2和Projector/LM新LR后授权复制隔离实施及正式提交命令。新增code/RSmol/samsone356m_nonloop_baseline_stage2与run_samsone356m_nonloop_baseline_stage2_3090.sh。复制原生baseline通用训练/四组优化器/最长探针，S2 reader和来源迁移/准入参考MeSH Stage2；274份baseline/MeSH Stage1-2/共享依赖原字节保护见parent_sources.json。仍Windows本地核心代码→用户GitHub→远程Linux权重数据执行，无子agent、安装联网、自动Git暂存commitpush或实际生产GPU提交。

默认--checkpoint为上述baseline最终23086，stage1_source严格核schema452/原baseline route/NONLOOP/23086/cursor[2,0]/2epochs、原recipe/1477384行geometry/context8192/contract自身checksum/发布SHA/完成scheduler元数据；完整模型键shape/FP32有限值/冻结checksum及逐值冻结参数/embedding-head别名/四组具名库存保持。原发布356M models/Samsone/samsone_356m_model_bf16.ckpt通过--base-checkpoint仅构造和冻结参照（SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8）。先原生构造、再strict覆盖baseline已学Projector/LM32/FinalNorm及全部冻结state逐值重核；不以发布值重置已学参数。来源torch.load仍读取载荷，但不构造/安装旧optimizer-moments/scheduler/RNG/游标，不重扫描Stage1数据；新Stage2 step0/AdamW/schedule/seed，CPU及节点绑定源和发布bytes-SHA。

直接原生LlamaModel/原Parameter对象，32×960/FF2560/15:5GQA/34111裁剪绑定词表/原RoPE-epsilon。L1→…→L32→FinalNorm/head，物理逻辑均32、新增参数0，无循环/memory/router/gate/LoRA/step embedding或额外Norm。baseline initialization/optimization/smoke/native_text/native_preprocessing五文件原字节复用，data.py与MeSH Stage2逐字节一致。两条Stage2分别继承各自Stage1结果，已学权重不要求相同；数据/训练预算/共有参数LR-WD对齐，32次与MeSH47次执行不称等FLOPs。

同data/Mizar/s2_samsone_paths_filtered_v2完整sealed S2，train.json完整直接答案、题选项gold原样，metadata seal/selection/TSV/audio_path_map/audio_audit覆盖核验。按sample_key映射原录音，AVQA旧chunk仅溯源；不重合并、筛选、补回或去重。CPU check_audio=False仅metadata/text，无音频stat/open/hash/decode/全库时长审计；节点raw staging核封存stat，正式按需SoundFileFP32→每声道16k→mono/首30右补480000→Whisper50，坏音频报告身份集体失败。相同lowercase/ASCII/prune/精确 answer: /SEP-audio50-SEP-prompt-full直接答案-EOS0，mask区别EOS/PAD0，动态右padding、8192实际context/max_tokens=None，无旧500/1024限制/截断。

固定2epochs/8GPU×micro4×GA4=GBS128/seed1234，每轮randperm(seed+epoch)、逐rank窗口与MeSH Stage2相同，无放回/补齐/丢尾/跨轮拼尾。按实际S2 seal N动态ceil(N/128)每轮、total两倍、ceil5%warmup；历史N272824时2132每轮/4264total/214warmup/尾56（每rank7、micro4+3、实际GA2）/545648曝光，不硬编码N配额或沿用Stage123086。native CE为每rank-local micro有效目标token均值再平均实际micro及活跃rank，非整update全局token均值；空rank零loss同步不计曝光，最终单出口CE无辅助项和router指标。

训练Projector/LM32/FinalNorm；冻结Whisper-pooler eval、SEP及绑定embed-head。FP32参数激活梯度moments/dropout0/noAMP-noTF32-noScaler-noKV-noactivationcheckpoint。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01、Norm-biasWD0，四具名组。Projector1e-6→1e-5→1e-6、LM32-FinalNorm1e-6→2e-5→2e-6；全程5%linearwarmup+cosine跨两轮不重启、共有参数逐更新LR/WD与MeSH Stage2一致。GA/DDP后一次globalclip1、非有限直接失败。shared-first后台raw staging私有/dev/shm/samsone356m_nonloop_stage2_<token>两轮一份，raw+32GiB余量/源前后stat/目标size/owner清理，复制完整后optimizer边界全rank切换，退出先停回收线程再清私有目录；最长S2序列actualmicro4/GA4两临时更新覆盖Adam moments后精确恢复模型/RNG、清临时optimizer不消费正式步，OOM不自动改batch精度或截断。原pdgpu3090/8GPU64CPU256G单节点/原镜像/mellow_c8204d8/Transformers4.54.1保持。

新route samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1/schema455/NONLOOP_STAGE2，完整模型/四组具名Adam moments-nextLR/epoch-update游标/各rank Python-NumPy-CPU-CUDA RNG及源-发布-数据-代码-环境合同。每1000及warmup/轮边界/末步保存，三关键点和最近2普通保留，历史N时214/1000/2000/2132/3000/4000/4264，最终model--step-4264.ckpt。仅本Stage2原outer最新未完成同合同snapshot full-resume，拒Stage1452、MeSH454或其他route/错组moment-LR；CPU绑定resume bytes/SHA节点加载前后重核、metrics备份回退、不reset模型optimizer-LR-RNG。每update CE/实际GBS/四LR/clip前后norm/读取模式；两轮精确覆盖/动态total/2N曝光/冻结保持/最终完整checkpoint逐值重读和training_report PASS/TRAINING_PASS才完成。

最终{report['tests']}/{report['tests']}本地离线CPU/Gloo通过、0skip，入口{report['seconds']}秒，源码稳定、274保护文件不变。来源真实小宽native32训练后tensor＋明确合成最终23086合同，经原baseline validator后核Stage2模型-only strict逐tensor/前向一致、无来源optimizer-RNG恢复/新optimizer空/错schema-route-partial-freeze-tie-inventory拒绝；发布构造为明确夹具，不称实际生产权重已加载。原生32层对象/状态/直接前向恒等、冻结绑定/labels-SEP-EOS-因果-全层梯度、生产960/2560/15:5 meta无新增库存；真实sealed S2准备/原录音map/完整tokenizer和WAV/直接答案>500保留与8192超限拒绝、data reader母本原字节及逐记录token/mask对齐MeSH；所有4264更新共有LR-WD/两轮采样分片geometry对齐、独立micro均值梯度参考；双Gloo micro4/GA4从该已训练baseline源初始化、33行S2两轮单真实样本空rank尾批、轮内和轮边界模型/四组Adam/RNG精确恢复及续训FP32容差一致；最长探针精确还原、staging-owner、真实BashCPU失败零提交/一次八卡提交/退出清理。合成完成元数据/发布构造/小音频模块/conda-vc为明确夹具；未读用户生产checkpoint/音频或执行CUDA-NCCL显存吞吐收敛。沙箱拒绝现有torchaudio读取后经本次命令批准仅本地沙箱外离线测试，未安装联网。

交付README/sync_files及audit_reports/samsone356m_nonloop_stage2_{{validation,delivery}}.json。用户本地按本包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_nonloop_baseline_stage2_3090.sh --check-args，再同入口不带check，CPU完整准入后一次八卡vc提交。--preflight-only可仅CPU。首次不传resume（指定baseline Stage1已默认--checkpoint，发布--base-checkpoint），中断仅本Stage2outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal、log/samsone356m_nonloop_baseline_stage2与index_cache。本条前插保留写入前最新RM全部原字节。

'''
assert not old.startswith(heading.encode('utf-8')),'already finalized'
assert rm.read_bytes()==old
rm.write_bytes((heading+'\n\n'+entry.lstrip()).encode('utf-8')+old)
assert rm.read_bytes().endswith(old)
entries=set((PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines())
entries.update(['RM.md','audit_reports/samsone356m_nonloop_stage2_validation.json','audit_reports/samsone356m_nonloop_stage2_delivery.json'])
(PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
delivery=dict(status='PASS_DELIVERY',code_identity=code_identity(),validated_source_unchanged=True,
    tests=report['tests'],skipped=report['skipped'],protected_files=len(parents),protected_changed=[],
    exact_baseline_runtime_files=exact,s2_reader_exact_mesh_stage2=True,sync_paths=len(entries),rm_prepend_only=True,
    previous_rm_sha256=hashlib.sha256(old).hexdigest(),
    source_checkpoint='baseline schema452/final23086 model-only',historical_geometry_example=geometry(272824),
    remote_command='bash code/RSmol/run_samsone356m_nonloop_baseline_stage2_3090.sh',
    production_execution='NOT_RUN',production_checkpoint_audio='REMOTE_ONLY_NOT_READ',git_commit_push='NOT_RUN')
(ROOT/'audit_reports/samsone356m_nonloop_stage2_delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
assert all((ROOT/n).is_file() for n in entries)
ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True)
assert ignored.returncode==1 and not ignored.stdout,ignored.stdout
for p in [*PACKAGE.glob('*.py'),*(ROOT/'tests'/n for n in ('test_samsone356m_nonloop_stage2.py',
    'samsone356m_nonloop_stage2_cpu_worker.py','validate_samsone356m_nonloop_stage2.py'))]:
    ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    assert all(line.rstrip()==line for line in p.read_text(encoding='utf-8').splitlines()),p
assert report['code_identity']==code_identity()
print(json.dumps(delivery,ensure_ascii=False))
