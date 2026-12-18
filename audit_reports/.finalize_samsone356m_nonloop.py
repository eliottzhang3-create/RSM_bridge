"""Publish baseline evidence and prepend RM while retaining its old bytes exactly."""
from pathlib import Path
import ast
import hashlib
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_nonloop_baseline.contract import code_identity,geometry
PACKAGE=ROOT/'code/RSmol/samsone356m_nonloop_baseline'
validation=ROOT/'audit_reports/samsone356m_nonloop_validation.json'
report=json.loads(validation.read_text(encoding='utf-8'))
assert report['status']=='PASS_LOCAL_CPU' and report['tests']==16 and report['skipped']==0
assert report['code_identity']==code_identity()
for n,h in report['source_raw_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
parents=json.loads((PACKAGE/'parent_sources.json').read_text())['files']
assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in parents.items())
rm=ROOT/'RM.md';old=rm.read_bytes()
heading='## 2026-12-18：交付Samsone356M原生32层非循环baseline，同MeSH完整v4两轮对照'
entry='''
用户要求原356M架构使用与五槽MeSH相同数据和训练预算，Projector1e-6→3e-5→3e-6、LM32/FinalNorm1e-6→5e-5→5e-6；只读计划后授权复制隔离实施与交付正式命令。新增code/RSmol/samsone356m_nonloop_baseline及run_samsone356m_nonloop_baseline_3090.sh，复制既有356M MeSH数据/两轮控制流/四舍五入与分组LR/完整恢复/staging/准入设施，模型保留原生LlamaModel。191份MeSH/原356M/共享依赖原字节保护见parent_sources.json。仍本地Windows核心代码→用户GitHub→远程Linux资产执行，未自动git暂存commitpush、安装联网或实际提交GPU，无子agent。

默认原发布/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt，SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8锁定，完整strict继承Whisper/pooler、已训练Projector、SEP、32层LM/Norm并转FP32，只模型初始化，新建optimizer/scheduler/RNG。构造源码与MeSH母本逐字节相同。原生32×960、FF2560、15:5GQA、34111裁剪绑定词表保持；直接原LlamaModel和原Parameter对象，L1→…→L32→FinalNorm/head、物理逻辑均32，新增参数0，无循环/MeSH/memory/router/LoRA/gate/step/norm改造。完整360M配置和tokenizer随包，不下载基础权重；初始化共有参数与MeSH逐值相同。

同data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4全部1477384行，AudioMCQ direct570625/CoT149899，ReasonAQA MCQ348411/yesno6625/open333969/caption67855，保留原题选项gold与完整目标，不重合并筛选/时长审计。绑定本包独立文本索引，同原生lowercase/ASCII/prune和精确 answer: 、SEP/audio50/SEP/prompt/full目标/EOS0，PAD/EOS0按mask区分，仅目标/EOS监督。原生8192上下文，max_tokens=None，不套500/1024或截断。CPU核metadata/seal/文本，不stat/open/decode音频；正式训练SoundFileFP32→每声道16k→mono/首30秒右补480000→Whisper50。2epochs2954768曝光，严格8GPU×micro4×GA4=128，每轮11543/尾8，总23086。seed1234+epoch同randperm和逐rank窗口，无放回/补齐/丢尾或跨轮拼尾。loss同用户选定MeSH配方：每rank-local micro有效答案/EOS token均值，再平均实际micro次数与活跃rank；非全update统一token均值，空rank仅零loss同步占位、不计曝光。单最终出口CE，无辅助loss。

冻结Whisper/pooler且eval、SEP和绑定embed/head；训练Projector、全部LM32/FinalNorm。全FP32/noAMP/noTF32/noScaler/dropout0/noKV/noactivationcheckpoint。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，Projector/LM矩阵WD.01，Norm/biasWD0，实际四具名组。共同起点1e-6、Projector峰3e-5/末3e-6、LM峰5e-5/末5e-6；全程ceil5%=1155线性warmup后cosine到23086，epoch2不重启。GA/DDP后统一globalclip1，非有限失败。共有初值/所有更新LR及WD/样本顺序/loss和曝光预算与MeSH对齐；32次与MeSH47次执行/28830新增参数的计算量不同，不称等FLOPs对照。

复用shared-first后台原字节staging，独立/dev/shm/samsone356m_nonloop_<token>一份供两轮，缺size仅节点补stat，raw+32GiB余量、源前后stat/目标大小/owner清理保持；完成后optimizer边界全rank统一切换。退出先停回收线程再清本私有目录。正式步前同作业最长序列actual micro4/GA4两临时更新覆盖已分配Adam moments显存，随后精确恢复模型/RNG并清临时optimizer，不消费正式步；OOM不自动改batch/精度或截断。

独立route samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/schema452，完整模型/四组具名moments/nextLR/游标/各rank Python-NumPy-CPU-CUDA RNG及代码数据环境初始化合同。每1000及1155/11543/23086保存，留三关键点和最近2普通；仅本outer最新未完成同合同snapshot恢复，拒MeSH451/其他路线/错组-moment-LR。CPU绑定resume bytes/SHA，节点加载前后重核；metrics备份回退，不reset模型optimizer/RNG。每update日志CE/实际GBS/四LR/clip前后norm/读取模式，无router字段。最终要求两轮精确覆盖23086/2954768、冻结保持和最终model--step-23086完整重读逐值一致才training_report PASS/TRAINING_PASS。

最终16/16本地离线CPU/Gloo通过、0skip，主体118.715秒/含交付122.111秒，源码测试期稳定、191保护文件不变。覆盖原生32层对象与状态/直接前向逐位恒等、同MeSH全部共有初始tensor/23086次LR及WD/两轮排列分片及完整v4文本记录逐值一致；native32/34111全tokenizer与真实WAV、CoT>500保留、labels/SEP/EOS/因果/全部32层和Projector梯度/冻结；生产960-2560-15:5 meta库存无新增；BF16完整模型-only来源strict继承和错SHA拒绝（源构造为明确夹具）；独立microbatch均值梯度参考、真实双Gloo micro4/GA4和33行两轮含单真实样本空rank尾批，轮内/轮边界恢复时模型/四组AdamW/RNG精确一致，续训FP32容差内一致；最长探针精确恢复、staging/owner、实际BashCPU失败零提交/一次八卡提交/退出清理。小音频encoder/features、合成发布构造及conda-vc为明确夹具；未读生产权重/音频或执行CUDA-NCCL显存/吞吐/收敛。沙箱拒绝既有torchaudio读取后经本次命令批准仅本地沙箱外测试，未安装联网。报告audit_reports/samsone356m_nonloop_{validation,delivery}.json。

用户本地按本包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_nonloop_baseline_3090.sh --check-args，再同入口不带check；CPU完整准入成功后一次vc提交。默认pdgpu3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。--preflight-only可只CPU。首次不传--resume-checkpoint，原发布权重/v4已默认；中断仅传本outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal、code/RSmol/log/samsone356m_nonloop_baseline和索引缓存。本条前插保留写入前RM全部原字节。

'''
assert not old.startswith(heading.encode('utf-8')),'already finalized'
assert rm.read_bytes()==old
rm.write_bytes((heading+'\n\n'+entry.lstrip()).encode('utf-8')+old)
assert rm.read_bytes().endswith(old)
entries=set((PACKAGE/'sync_files.txt').read_text().splitlines())
entries.update(['RM.md','audit_reports/samsone356m_nonloop_validation.json','audit_reports/samsone356m_nonloop_delivery.json'])
(PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
delivery=dict(status='PASS_DELIVERY',code_identity=code_identity(),validated_source_unchanged=True,
    tests=report['tests'],skipped=report['skipped'],protected_files=len(parents),protected_changed=[],sync_paths=len(entries),
    rm_prepend_only=True,previous_rm_sha256=hashlib.sha256(old).hexdigest(),
    initialization_source_exact=(PACKAGE/'initialization.py').read_bytes()==(ROOT/'code/RSmol/samsone356m_mesh_l14_28x2/initialization.py').read_bytes(),
    data_source_exact=(PACKAGE/'data.py').read_bytes()==(ROOT/'code/RSmol/samsone356m_mesh_l14_28x2/data.py').read_bytes(),
    remote_command='bash code/RSmol/run_samsone356m_nonloop_baseline_3090.sh',
    production_execution='NOT_RUN',production_checkpoint_audio='REMOTE_ONLY_NOT_READ',git_commit_push='NOT_RUN')
assert delivery['initialization_source_exact'] and delivery['data_source_exact']
(ROOT/'audit_reports/samsone356m_nonloop_delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
assert all((ROOT/n).is_file() for n in entries)
ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True)
assert ignored.returncode==1 and not ignored.stdout,ignored.stdout
for p in [*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_nonloop.py',ROOT/'tests/samsone356m_nonloop_cpu_worker.py',ROOT/'tests/validate_samsone356m_nonloop.py']:
    ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    assert not [i for i,line in enumerate(p.read_text().splitlines(),1) if line.rstrip()!=line],p
assert report['code_identity']==code_identity()
print(json.dumps(delivery,ensure_ascii=False))
