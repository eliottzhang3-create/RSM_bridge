# Samsone SPRI 非循环 baseline：从 Stage1 最终权重继续训练两轮

从 `samsone_spri_stage1` 复制隔离，并复用循环版已经验证的通用两轮控制流和恢复规则。
原Stage1、循环版、评测、诊断及producer不修改；保护摘要见 `parent_sources.json`。
Windows本地维护代码，经用户GitHub同步；生产权重/数据和训练在远程Linux。

## 初始化与对照设置

固定来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2/formal_20261217_012050081194372/formal/checkpoints/model--step-11543.ckpt
```

严格核Stage1 schema42/route/最终11543/cursor/recipe/geometry、完整FP32模型与具名库存、冻结值及原发布SHA。
逐值继承训练后Projector/Attention/Norm/Shared/Routed/Router；新增参数0。
新隔离MoE与来源前向用固定短序列检查logits逐位相同，CPU初始化artifact还要求每个tensor等于训练后来源。
不重新SVD、不重置Router/专家，不继承Stage1 optimizer/scheduler/RNG或数据游标。
这是从已训练1轮的Stage1结果**额外继续2轮**；首次新建五组AdamW和scheduler。

| 项目 | 非循环 baseline | 循环版 |
|---|---|---|
| 结构 | 原生L1–30，各执行一次 | L1–5→L6–25两遍→L26–30 |
| 物理/逻辑层 | 30/30 | 30/50 |
| MoE | L6–25，Shared1/Routed4/Top2 | 同一结构，执行两遍 |
| 实际MoE调用 | 20 | 40 |
| 辅助项 | mean20 LB/z | mean40 LB/z |
| 循环adapter/step embedding | 无 | 有 |
| 数据/更新预算/原参数LR | 对齐 | 对齐 |

该对照匹配样本曝光和optimizer更新预算，不是等FLOPs；日志报告计算耗时和显存。

## 数据、loss、优化器

复用已封存 `data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4`，1477384条：
AudioMCQ direct570625/完整CoT149899；ReasonAQA MCQ348411/yes-no6625/open333969/caption67855。
不重新合并、过滤、重排选项或审计全库音频时长。保留已有gold对应和完整原监督。
每轮 `randperm(seed1234+epoch0based)` 与循环版相同，无放回/不补行/不丢尾/不跨轮拼尾。
2epochs / 2954768曝光 / 8GPU×micro4×GA4=GBS128 / 11543更新每轮 / 总23086 / 每轮尾8。

原生小写和prune map、精确 ` answer: `、`SEP/audio50/SEP/prompt/full answer or CoT/EOS0`。
只监督目标及EOS；audio/SEP/prompt/pad为-100；EOS/PAD同0用mask区分。实际8192上下文，不截断、不套500限制。
CPU准入只核封存metadata/文本索引/模型，不stat/open/decode音频；正常训练按样本解码。

`loss = global_answer_token_CE + .01*mean20(LB) + .0001*mean20(z)`。
CE分母是整个optimizer update跨所有rank/micro的有效答案+EOS token数。
LB/z在rank-local micro内独立计算并排除padding/dummy，对20次MoE调用取均值，再平均实际非空rank-micro。
LB=`4*sum_e(count_top2_e/(2N))*mean_softmax_e`；z=`mean(logsumexp(logits)^2)`。
不改变CE归约、不重复乘系数，无额外辅助目标。

从update1更新Projector及全部LM Attention/Norm/FinalNorm/dense FFN/Shared/Router/Routed GateUpDown。
继续冻结Whisper/pooler并eval、SEP、绑定embedding/head。**没有前10% GateUp冻结和200步局部预热。**
FP32/noAMP/noTF32/noGradScaler/dropout0/noactivation-checkpoint；AdamW(.9,.999),eps1e-8,foreach/fused=False。

| 参数组 | 起点 | 峰值 | 终点 | WD |
|---|---:|---:|---:|---:|
| Projector/主干矩阵 | 1e-6 | 1e-5 | 1e-6 | .01 |
| 原Norm/bias | 1e-6 | 1e-5 | 1e-6 | 0 |
| Routed Down | 1e-6 | 4e-5 | 4e-6 | .01 |
| Routed Gate/Up | 1e-6 | 4e-5 | 4e-6 | .01 |
| Router | 1e-6 | 8e-5 | 8e-6 | 0 |

跨两轮连续5% Linear Warmup（1155更新）＋Cosine；第1次起点、第1155次峰值、第23086次终点。
epoch2不重启。DDP/GA归约后一次全局clip1，非有限loss/梯度明确失败，不静默跳步。

## 同步与正式提交

本地审阅提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_nonloop_baseline/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated two-epoch nonloop SPRI baseline"
git push
```

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_spri_nonloop_baseline_3090.sh --check-args
bash code/RSmol/run_samsone_spri_nonloop_baseline_3090.sh
```

`--check-args`纯预览无ML/资产读取/提交；正式入口CPU准入成功后只提交一次。
默认pdgpu-3090/8GPU/64CPU/256G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。
`--preflight-only`只CPU；可显式 `--queue pdgpu-5090`、`--memory-gib N`。
`--checkpoint`为指定Stage1最终模型，`--initial-checkpoint`为原发布构造/冻结参照，后者不覆盖训练后权重。
不用重生成manifest或预先运行诊断；初始化/index/output均独立命名空间。

沿用shared-first原字节staging，一份作业私有 `/dev/shm/samsone_spri_nonloop_<token>`供两轮共用；
缺size仅节点补stat，容量+32GiB余量、源前后stat/目标大小、owner/token清理保持。
全复制完在optimizer边界全rank切换。正式更新前最长样本actual micro4/GA4执行两临时更新含已分配Adam moments/诊断，
然后恢复模型/RNG并清临时optimizer，不消费正式步数。OOM不自动降低batch/精度或截断数据。

## 输出、日志和恢复

默认新外层：

```text
outputs/RSmol/samsone134m_spri4_nonloop_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_<timestamp>/
  formal/metrics.jsonl
  formal/checkpoints/model--step-23086.ckpt
  formal/config_audit.json
  formal/node_smoke.json
  formal/training_report.json
```

日志/准入配置：`code/RSmol/log/samsone_spri_nonloop_baseline/`。
每update持久化CE/LBmean20/zmean20/加权值、五LR、裁剪前后norm、有效token/实际GBS/吞吐/显存/读取模式。
每10步控制台输出20×4路由计数/assignment share及路由熵。
每100及首2/warmup/epoch边界/末步，保存加权(LB+z)/CE梯度比和Routed/Shared输出Fro比。
输出比基于全部有效audio/SEP/prompt/answer token跨rank/micro平方和，不平均各批次比值；近零Shared分母为null。
不记录不存在的第二遍门控或跨遍路由指标。

每1000及1155/11543/23086保存schema432完整模型/五组具名moments/nextLR/epoch游标/各rank RNG。
保留三个关键点和最近2普通checkpoint；拒绝Stage1 schema42、循环schema431、错组/moment/scheduler或非最新快照。
同一外层恢复：

```bash
bash code/RSmol/run_samsone_spri_nonloop_baseline_3090.sh \
  --resume-checkpoint /actual/original/outer/formal/checkpoints/model--step-STEP.ckpt
```

最终需要TRAINING_PASS及training_report PASS、complete_all_epochs_coverage=true、2954768曝光、23086更新和checkpoint重读一致。
SUBMITTED不表示训练完成；首次训练不要把Stage1传给--resume-checkpoint。

## 验证范围

使用已有依赖，不安装：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_nonloop.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

本地检查覆盖实际schema42模型恢复/逐值继承和输出恒等/无SVD或旧optimizer，native30/34111完整tokenizer和真实WAV，
独立mean20/分支/全局梯度参考、五组update1全训练、完整CoT>500、padding/dummy/因果探针，
与循环版数据排列及全部原参数LR逐点对齐，生产576/1536/9:3 meta库存，
真实双Gloo稀疏GA/空rank尾批、两轮及epoch边界完整恢复、最长探针状态恢复、staging/owner，
实际Bash预览/CPU失败零提交/单次八卡提交（conda-vc为夹具）。
音频encoder/features/发布构造接口是明确测试夹具；未读取用户生产checkpoint/音频或运行CUDA/NCCL/收敛。

最终本地验收：**14/14 CPU/Gloo通过，0skip**，主体134.636秒/含交付135.674秒，Transformers4.54.1。
源码测试期间稳定，125份既有文件原字节保持；报告 `audit_reports/samsone_spri_nonloop_{validation,delivery}.json`。
