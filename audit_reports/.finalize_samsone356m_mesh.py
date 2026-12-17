"""Publish delivery evidence and prepend handoff without altering existing RM bytes."""
from pathlib import Path
import hashlib
import json
import sys
import ast
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_mesh_l14_28x2.contract import code_identity,RECIPE,geometry
PACKAGE=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2'
report=json.loads((ROOT/'audit_reports/samsone356m_mesh_validation.json').read_text(encoding='utf-8'))
assert report['status']=='PASS_LOCAL_CPU' and report['tests']==15 and report['skipped']==0
assert report['code_identity']==code_identity()
for name,wanted in report['source_raw_sha256'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==wanted,name
parent=json.loads((PACKAGE/'parent_sources.json').read_text())['files']
assert not [n for n,h in parent.items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
rm=ROOT/'RM.md'
old=rm.read_bytes()
heading='## 2026-12-17：交付Samsone356M L14–28两遍五槽MeSH，原发布权重与完整v4两轮训练'
entry='''
用户先要求充分只读调研，确认从原发布Samsone356M开始、严格8GPU×micro4×GA4、沿旧356M的microbatch均值CE；随后授权复制隔离实施及交付正式命令。新增code/RSmol/samsone356m_mesh_l14_28x2与run_samsone356m_mesh_l14_28x2_3090.sh，组合356M原生构造/训练、旧五槽MeSH、SPRI非循环baseline v4数据/两轮控制流与分组LR/恢复；163份母本及共享依赖原字节保护（parent_sources.json）。仍Windows本地代码→用户GitHub→远程Linux资产执行，未自动暂存commitpush、安装升级、联网下载或实际提交生产GPU，无子agent。

默认/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt完整strict继承Whisper/pooler、已训练projector、SEP、LM并转FP32，发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8锁定；只模型初始化，不恢复旧optimizer/scheduler/RNG。保留原32×960、FF2560、15:5 GQA、34111绑定词表。先strict加载，再接管原层对象，不调用post_init重置旧权重。layers[0:13]→共享layers[13:28]两遍→layers[28:32]→FinalNorm/head，物理32/逻辑47。五槽[B,5,T,960]每forward重新初始化m0=Prelude前完整多模态h_emb，其余零；全部槽加性可写。pre两router query/value为Prelude输出；loop两router query为对应Core输入，write value为Core输出，read_final在第二次写后读再进Coda。六独立Linear960→5含bias，仅新增28830参数/12张量。weight全零；bias依次write_pre[0,5,0,0,0]、read_pre[0,4.8,-2.5,-2.5,-2.5]、write_0[0,0,5,0,0]、read_0[0,4.8,1.85,-2,-2]、write_1[0,0,0,5,0]、read_final[-.5,-.5,4,1.5,-.5]。无MoE/LoRA/额外Norm/gate/step embedding/中间CE，最终出口一次；同token原RoPE，不增加序列位置，两遍完整反传不除2。本次禁KV缓存，不包含增量47-slot KV评测实现。

直接复用已PASS的data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4全部1477384行：AudioMCQ direct570625/CoT149899，ReasonAQA MCQ348411/yesno6625/open333969/caption67855。目录名134m仅历史命名，绑定随包360M完整tokenizer/config建立独立文本索引；原manifest、题选项gold、完整CoT保持，不重新合并/筛选/时长审计。原生小写/ASCII/prune与精确 answer: ，SEP/audio50/SEP/prompt/full target/EOS0，只目标及EOS监督，EOS/PAD同0按mask区分。实际8192上下文，AudioLM max_tokens=None，不带旧500/1024限制，不截断。CPU只核封存metadata与文本；训练正常SoundFileFP32→16k→mono/首30秒右补→Whisper50。2epochs、2954768曝光，8×micro4×GA4=128，每轮11543/尾8，总23086；randperm(seed1234+epoch)无放回/补齐/丢尾或跨轮拼尾。按用户确认，loss是每rank-local micro有效目标token均值，再平均实际micro次数/活跃rank，非整个update全局token均值，无LB/z。

未指定项实施时已说明默认：FP32/noAMP/noTF32/noScaler/noactivationcheckpoint/dropout0，Whisper/pooler eval冻结、SEP和绑定embed-head冻结；projector/LM32含finalnorm/六routers从首步训练。AdamW(.9,.999)/eps1e-8/foreach与fusedFalse，projector与LM矩阵WD.01，Norm/bias及router全部WD0；DDP/GA后globalclip1，非有限失败。三类独立LR共同起点1e-6，峰projector3e-5/LM5e-5/router1e-4，末3e-6/5e-6/1e-5；为WD拆成五具名optimizer组。全程ceil5%=1155线性warmup后cosine至23086，epoch2不重启。shared-first后台原字节staging，缺size仅节点补stat，原字节+32GiB余量、源前后stat/目标size/owner清理；独立/dev/shm/samsone356m_mesh_<token>，完成后optimizer边界全rank切换，两轮共一份。节点最长保留样本真实micro4/GA4两临时更新覆盖Adam moments，之后精确恢复模型/RNG并清临时optimizer，不消费正式步；OOM不自动降batch/精度或截断。

新route samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/schema451，完整模型/五组具名moments/nextLR/游标/各rank Python-NumPy-CPU-CUDA RNG及代码数据环境来源合同；每1000及1155/11543/23086保存，保留三关键点与最近2普通。只本outer最新未完成同合同snapshot恢复；CPU绑定resume bytes/SHA、GPU加载前后重核，metrics备份回退，不reset routers。每update记录CE/实际GBS/五LR/裁剪前后norm/六router有效token均值概率熵/音频读取模式。最终两轮精确覆盖/23086/2954768、冻结保持和最终checkpoint重读逐值一致，training_report PASS/TRAINING_PASS才算训练完成。

最终15/15本地离线CPU/Gloo通过、0skip，主体183.341秒/含交付190.784秒，源码稳定、163保护文件不变。覆盖真实小宽native32/34111与完整tokenizer、独立五槽公式/query/输出/梯度参考、生产960/2560/15:5 meta库存28830新增、原生labels/SEP/EOS/47轨迹/因果和全部32层与六router梯度、真实WAV和v4 CoT>500、strict BF16模型-only来源继承/新optimizer及错来源拒绝、三LR端点/尾批、真实两Gloo rank的不同目标长度micro均值独立梯度参考与空rank尾批、GA4两轮轮内及轮边界恢复完整模型/Adam/RNG、最长探针精确恢复、staging/owner、实际Bash预览/CPU失败零提交/单次八卡提交/失败清理。首轮完整trainer测试抓到旧S2 verifier引用，已改本包v4 verifier并补CPU准入后完整复验通过。源构造/音频encoder/features/conda-vc为明确夹具，未读用户生产权重/音频或运行CUDA-NCCL显存吞吐/收敛；沙箱拒绝既有SoundFile读取后经本次命令批准仅本地沙箱外测试。audit_reports/samsone356m_mesh_validation.json与delivery.json记录边界。

用户本地按本包sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_3090.sh --check-args，再同入口不带check，CPU完整准入后一次vc提交。默认pdgpu3090/8GPU64CPU256G单节点/原镜像/mellow_c8204d8/Transformers4.54.1。可--preflight-only仅CPU。首次不传--resume-checkpoint，发布初始化已默认；中断恢复只传本outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal与code/RSmol/log/samsone356m_mesh_l14_28x2，最终model--step-23086.ckpt。本条前插保留写入前RM全部原字节。

'''
if not old.startswith(heading.encode('utf-8')):
    assert rm.read_bytes()==old
    rm.write_bytes((heading+'\n\n'+entry.lstrip()).encode('utf-8')+old)
    assert rm.read_bytes().endswith(old)
entries=set((PACKAGE/'sync_files.txt').read_text().splitlines())
entries.update(['RM.md','audit_reports/samsone356m_mesh_validation.json','audit_reports/samsone356m_mesh_delivery.json'])
(PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
delivery=dict(status='PASS_DELIVERY',code_identity=code_identity(),validated_source_unchanged=True,
    tests=report['tests'],skipped=report['skipped'],protected_files=len(parent),protected_changed=[],
    sync_paths=len(entries),rm_prepend_only=True,previous_rm_sha256=hashlib.sha256(old).hexdigest(),
    initialization_source_lf_equivalent=(PACKAGE/'initialization.py').read_text()==(ROOT/'code/RSmol/samsone356m_s2_full_finetune/initialization.py').read_text(),
    remote_command='bash code/RSmol/run_samsone356m_mesh_l14_28x2_3090.sh',
    production_execution='NOT_RUN',production_checkpoint_audio='REMOTE_ONLY_NOT_READ',git_commit_push='NOT_RUN')
assert delivery['initialization_source_lf_equivalent']
(ROOT/'audit_reports/samsone356m_mesh_delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
assert all((ROOT/n).is_file() for n in entries)
assert report['code_identity']==code_identity()
print(json.dumps(delivery,ensure_ascii=False))
