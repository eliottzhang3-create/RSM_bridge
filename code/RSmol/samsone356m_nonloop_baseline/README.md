# Samsone356M 原生32层单遍 baseline：完整v4训练两轮

本路线从已交付MeSH两轮训练设施复制隔离，保留原生356M架构，供相同数据/更新预算的结构对照。
本地Windows维护核心代码，用户经GitHub同步，权重、数据、音频及GPU训练位于远程Linux。
191份MeSH/旧356M/共享依赖的原字节保护摘要见`parent_sources.json`；旧路线保持不变。

## 模型与初始化

默认初始化：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

完整strict继承原发布Whisper/pooler、Projector、学习SEP、LM及Norm，发布SHA256锁定
`8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
转FP32，只加载模型，不恢复发布optimizer/scheduler/RNG或数据游标。
原生32×960、FF2560、15:5 GQA、原RoPE/epsilon、34111裁剪词表及绑定embedding/head保持。
直接使用原生`LlamaModel`和原层对象：L1→…→L32→FinalNorm/head，物理/逻辑均32，新增参数0。
不安装循环/MeSH/memory/router/LoRA/gate/step embedding或额外Norm，不以关闭循环的改造模型代替原生模型。
完整SmolLM2-360M配置/tokenizer随包交付，只用于架构/分词；全部模型值来自同一Samsone发布权重，不下载基础权重。

## 与MeSH对齐的训练设置

数据直接复用：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4
```

1477384行：AudioMCQ direct570625/完整CoT149899；ReasonAQA MCQ348411/yes-no6625/open333969/caption67855。
同一sealed v4、原有题目/选项/gold及全部目标；不重合并、过滤、重排选项或重新审计全库时长。
同seed1234，每轮randperm(seed+epoch)，逐更新/逐rank样本分配与MeSH相同，无放回/补齐/丢尾或跨轮拼尾。
固定2epochs、8GPU×micro4×GA4=GBS128，每轮11543更新/尾8条，总23086更新、2954768曝光。
每轮尾批实际一次micro、每rank1条，按实际micro次数和活跃rank归一化。

原生lowercase/ASCII清理/prune和精确` answer: `，序列`[SEP][audio50][SEP][prompt][完整答案或CoT][EOS0]`。
只有目标及EOS参与原生shifted CE，PAD/EOS同0按mask区分，动态右padding。
实际8192上下文、`max_tokens=None`；保留完整目标，不带旧500/1024限制，超限明确失败，不截断。
loss保持MeSH版本的microbatch均值：每rank/micro内有效目标token均值，再平均活跃rank及实际micro次数。
不是整个update的统一token均值，不额外按样本数加权；空rank做零loss图同步，占位不计训练曝光。
仅最终出口CE，无其他辅助loss。

训练Projector、32层decoder及FinalNorm；冻结Whisper/pooler且eval、学习SEP和绑定embedding/head。
参数/激活/梯度/Adam moments全FP32，dropout0，无AMP/TF32/GradScaler/KV cache/activation checkpoint。
AdamW betas(.9,.999)、eps1e-8、foreach/fused=False；矩阵WD.01，Norm/bias WD0。
DDP/GA后所有训练参数一次globalclip1再optimizer.step，非有限明确失败，不跳步。

| 参数类别 | 首次更新 | 峰值（1155） | 最终更新（23086） |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32及FinalNorm | 1e-6 | 5e-5 | 5e-6 |

两类独立LR端点，全程ceil5%=1155步linear warmup后cosine，跨epoch连续，不重新预热。
因WD分为Projector decay/no-decay、LM decay/no-decay四具名optimizer组。
共有参数初值、逐更新LR、WD、数据顺序、loss和更新预算均与MeSH一致；
该对照匹配样本曝光及更新，原生32次执行与MeSH47次执行/新增28830参数的计算量不同。

## 作业与数据生命周期

CPU准入核metadata/seal/完整tokenizer及文本索引，不stat/open/decode音频或重做时长审计。
正式训练按需SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50，音频/projector每forward各执行一次。
损坏音频明确报样本身份并集体失败，不跳样本。shared-first后台原字节复制至独立
`/dev/shm/samsone356m_nonloop_<token>`，缺size只在节点补stat，容量含32GiB训练余量；源前后stat/目标size/owner清理保持。
全部复制完成后optimizer边界全rank切换，两轮共一份；退出先停止回收线程再清私有目录。
同一次GPU作业中，以最长样本真实micro4/GA4执行两临时更新（包括Adam moments分配后显存），随后精确恢复模型和RNG、丢弃临时optimizer，不消费正式步数。
OOM不自动改batch/精度或截断。固定pdgpu-3090/8GPU/64CPU/256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。

## 同步与正式提交

本地仓库根由用户审阅提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_nonloop_baseline/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M native32 two-epoch baseline"
git push
```

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_nonloop_baseline_3090.sh --check-args
bash code/RSmol/run_samsone356m_nonloop_baseline_3090.sh
```

入口CPU完整准入成功后只提交一次vc；`--check-args`纯预览，`--preflight-only`只CPU不提交。
支持data/checkpoint/text-model/whisper/output/index-cache/workers/host-memory/queue覆盖，batch与精度固定。
首次不传resume，原发布权重和v4数据已默认配置，不需重生成manifest。

## 输出与完整恢复

独立route：`samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1`，checkpoint schema452。
默认outer为`outputs/RSmol/<route>/formal_<timestamp>/`，训练产物位于`formal/`。
日志/准入配置为`code/RSmol/log/samsone356m_nonloop_baseline/`，索引缓存独立，不覆盖MeSH缓存或原始数据。
每update记录CE、实际GBS、四LR、梯度裁剪前后norm和音频读取模式；不记录不存在的router统计。
完整checkpoint保存模型、四组具名Adam moments/nextLR、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG及来源/数据/代码/环境合同。
每1000及1155/11543/23086保存，保留三关键点及最近2普通快照，最终`model--step-23086.ckpt`。
只本route同合同、原outer最新未完成snapshot可恢复，拒MeSH451/其他路线/错组或moments；
CPU绑定resume bytes/SHA，GPU加载前后重核，恢复不重置模型/optimizer/LR/RNG，metrics备份回退。

```bash
bash code/RSmol/run_samsone356m_nonloop_baseline_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

最终要求两轮精确覆盖、23086更新/2954768曝光、冻结保持、完整checkpoint重读逐值一致和training_report PASS/TRAINING_PASS。
READY_FOR_GPU/SUBMITTED不代表生产训练完成或正式评测分数。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_nonloop.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

覆盖原生32层对象/权重/直接前向恒等、与MeSH共有初值/逐更新LR及WD/采样/完整v4 token一致、
native32/34111完整tokenizer和真实WAV/CoT>500、strict BF16模型-only继承/新optimizer、原生labels/因果/全部32层梯度、
生产960/2560/15:5 meta库存、microbatch均值独立梯度参考、真实双Gloo micro4/GA4及空rank尾批、轮内与轮边界完整恢复、
最长探针精确还原、staging/owner、真实Bash预览/CPU失败零提交/一次八卡提交/退出清理。
发布构造、小音频encoder/features及conda/vc为明确夹具；实际生产权重/音频、CUDA/NCCL显存/吞吐和收敛需远程证据。
报告：`audit_reports/samsone356m_nonloop_validation.json`和`audit_reports/samsone356m_nonloop_delivery.json`。

最终本地验收 **16/16通过，0跳过**，主体118.715秒、含交付检查122.111秒。
源码测试期间稳定，191份母本及共享依赖原字节保持。
双Gloo测试使用micro4/GA4、33行两轮含单真实样本空rank尾批；分别在轮内和轮边界中断，
恢复时模型/四组AdamW/RNG精确一致，继续训练与连续路径在FP32容差内一致。
共有参数的全部23086次LR、WD、两轮排列及文本索引记录逐值对齐MeSH；原生前向与原模型逐位一致。
沙箱拒绝读取现有torchaudio依赖后，经本次命令授权仅在本地沙箱外运行离线测试；未安装联网或执行生产GPU。
