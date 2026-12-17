# Samsone134M SPRI：5＋20×2＋5 门控循环训练

从 `samsone_spri_stage1` 复制隔离，继承Stage1最终11543全部权重，训练2epochs。
不修改原Stage1训练、正式评测、诊断和manifest producer；保护摘要见 `parent_sources.json`。
本地Windows只维护核心代码，经用户GitHub同步；生产权重/数据/训练在远程Linux。

## 固定训练设置

初始化：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2/formal_20261217_012050081194372/formal/checkpoints/model--step-11543.ckpt
```

沿用严格schema42 Stage1模型恢复，核完整recipe/几何/来源发布权重SHA/冻结值/参数库存/完整FP32 state。
只恢复模型，不恢复Stage1 optimizer、scheduler、RNG或数据游标；不重新SVD、不重置Router或专家。
实际新循环初始化独立封存在initialization_cache，首次CPU构建、后续校验复用。

| 项目 | 固定值 |
|---|---|
| 结构 | L1–5 → L6–25 Pass1 → 同一L6–25 Pass2 → L26–30 → Final Norm/head |
| 层数 | 物理30、逻辑50，恰好40次MoE调用 |
| MoE | Shared1＋Routed4 / Top2，每遍重新路由 |
| 第二遍 | 克隆训练后Norm；Attention与整个Shared+Routed各自逐token标量门 |
| 门初始化 | weight=0、bias=-3、sigmoid≈0.0474259；入口step embedding=0 |
| 新增参数 | 20×(4×576+2)+576=46,696，无LoRA |
| 训练 | 2epochs / 1477384行每轮 / 2954768曝光 |
| 批量 | 8GPU×micro4×GA4=GBS128；每轮11543更新/末批8条；共23086更新 |
| 精度 | FP32，禁AMP/TF32/GradScaler；dropout0；不做activation checkpointing |
| 优化器 | AdamW betas=(.9,.999), eps=1e-8, foreach/fused=False |
| 梯度 | 完整两遍反向、不detach；DDP/GA完成后所有更新参数一起clip1，非有限值报错 |
| 冻结 | Whisper/pooler eval、SEP、绑定embedding/head |
| 更新 | Projector及其余全部LM、Router、Routed Gate/Up/Down、新适配器从update1一起训练 |

第一遍沿用原Norm/完整残差；第二遍分别执行 `x += sigmoid(gate(Norm2(x))) * sublayer(Norm2(x))`。
共享Attention/Shared/Experts/Router只在optimizer登记一次。门控很小仍执行第二遍，不是自动省算力。
Step embedding训练后可能非零；关闭第二遍的诊断同时跳过step embedding。

## 数据、loss和连续学习率

直接使用已封存 `data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4`：
AudioMCQ直接570625、完整CoT149899；ReasonAQA MCQ348411、yes/no6625、open333969、caption67855。
保留现成选项/正确答案，不再过滤、合并、重排选项或审计全库音频时长。
CPU准入完整核元数据与原生文本索引，不stat/open/decode音频；正常训练按样本解码。
小写/native prune map、`SEP/audio50/SEP/prompt+' answer: '/full target/EOS0`、实际8192上下文；不截断。
CE只监督完整目标及EOS；prompt/audio/SEP/pad标签-100；EOS/PAD同0按mask区分。
每轮 `randperm(seed1234+epoch0based)`，恰好一次覆盖，不补行/不丢尾/不跨轮拼尾批。

`loss = global_answer_token_CE + .01*mean40(LB) + .0001*mean40(z)`。
CE只在最终出口计算一次，分母为整个update跨所有rank/micro的有效答案+EOS token数。
各MoE调用在rank-local micro内排除padding/dummy后独立计算LB/z，先mean40，再mean实际非空rank-micro。
不把两遍计数混合后才算LB、不只读第二遍last、不按门值缩放aux、不除CE梯度或loss以2。
无中间CE/蒸馏/门控奖励/隐藏一致性/GRPO。

| 参数组 | 起点 | 峰值 | 终点 | WD |
|---|---:|---:|---:|---:|
| 主干/Projector矩阵 | 1e-6 | 1e-5 | 1e-6 | .01 |
| 原Norm/bias | 1e-6 | 1e-5 | 1e-6 | 0 |
| Routed Down | 1e-6 | 4e-5 | 4e-6 | .01 |
| Routed Gate/Up | 1e-6 | 4e-5 | 4e-6 | .01 |
| Router | 1e-6 | 8e-5 | 8e-6 | 0 |
| 新门控矩阵 | 1e-6 | 5e-5 | 5e-6 | .01 |
| 新Norm/bias/step embedding | 1e-6 | 5e-5 | 5e-6 | 0 |

单一两轮全局scheduler：update1起点，update1155达到峰值，随后cosine到update23086终点。
epoch2不重启；无前10% Gate/Up冻结或200步局部预热。

## 正式同步与提交

本地仓库根，审阅后提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_loop_5_20x2_5/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated gated SPRI loop training for two epochs"
git push
```

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_spri_loop_5_20x2_5_3090.sh --check-args
bash code/RSmol/run_samsone_spri_loop_5_20x2_5_3090.sh
```

纯预览不导入ML/读资产/提交；正式入口先完成CPU准入，然后单次vc提交。
默认pdgpu-3090、8GPU/64CPU/256G/1node、原镜像及mellow_c8204d8，Transformers4.54.1。
可选 `--preflight-only` 只CPU不提交，`--queue pdgpu-5090`、`--memory-gib N`。
`--checkpoint`仍指来源Stage1最终11543；`--initial-checkpoint`指原发布134M，两者用途不同。
不需要重生成manifest，不需要先运行独立诊断或重做SVD。

正式节点复用shared-first后台原字节staging，全复制完optimizer边界全卡切换，一份tmpfs覆盖两轮；
保留缺size补stat、容量/inode相关底层文件错误、32GiB余量、源前后stat/目标大小/作业所有权清理。
节点首次正式更新前，以最长样本重复到micro4/GA4执行两次真实optimizer更新探针，覆盖Adam moments已分配阶段及诊断路径；
随后逐值恢复模型、清空临时optimizer、恢复各rank RNG，不消费正式步数。
CUDA显存不足会明确失败，不自动降精度/batch或截断样本。

## 输出与恢复

默认独立外层：

```text
outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_<timestamp>/
  formal/metrics.jsonl
  formal/checkpoints/model--step-23086.ckpt
  formal/config_audit.json
  formal/node_smoke.json
  formal/training_report.json
```

日志和准入配置：`code/RSmol/log/samsone_spri_loop_5_20x2_5/`。
每1000步及1155/11543/23086保存schema431完整模型/七组具名AdamW/nextLR/游标/全部rank RNG。
保留三个关键点及最近两个普通checkpoint。恢复原外层输出，拒绝旧Stage1/schema42、不同合同或非最新快照：

```bash
bash code/RSmol/run_samsone_spri_loop_5_20x2_5_3090.sh \
  --resume-checkpoint /actual/original/outer/formal/checkpoints/model--step-STEP.ckpt
```

每update保存CE/LBmean40/zmean40、两遍各mean20、加权项、七组LR、clip前后norm、吞吐/显存/读取模式。
路由数组轴为 `[pass1_or_2][physical_L6_to_L25][expert]`；每10步控制台输出。
每100及首两步/warmup/epoch边界/末步，记录加权aux/CE梯度比、两遍Routed/Shared Fro比，
第二遍Attention/MoE门均值/标准差/min/max/关闭饱和比例、门后增量/残差流Fro比、Top2跨遍重合与更换比例。
范数基于全部有效token/rank/micro平方和；重合区分两个/一个/零个专家相同。
门和分支统计的token范围明确为所有有效audio/SEP/prompt/answer，不能当作答案专属指标。

完成以 `training_report.status=PASS`、`complete_all_epochs_coverage=true`、总曝光2954768、23086更新及最终checkpoint重读一致为准。
SUBMITTED仅表示任务入队。两轮内中断恢复从完整快照继续，不用Stage1 optimizer状态。

## 验证与边界

使用已有依赖、不安装：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_loop.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

测试使用真实原生30层小宽度LM、完整34111头/tokenizer、合成WAV与小音频encoder/features。
覆盖门零恒等、独立第二遍参考、40调用loss/两遍路由、eager/SDPA的六步KV与chunk对照、因果/padding/dummy，
全参数梯度/七组/连续两轮日程与尾批、独立全局梯度参考、双Gloo稀疏GA/空rank与跨epoch完整恢复，
真实初始化artifact及准入无音频、实际Bash预览/CPU失败零提交/单次八卡提交（conda-vc为夹具）。
未访问远程生产checkpoint/音频、未实跑CUDA/NCCL显存/吞吐或收敛，不能把本地夹具称生产训练成功。

循环设计参考：[acytoo教程](https://acytoo.com/ladder/llm-tut-12-loop-transformer/)，
使用第二遍独立Norm/逐token残差门/step embedding；本版本固定完整KV，无混合缓存或GRPO。

最终完整离线CPU/Gloo验收：**15/15通过，0skip**，主体103.597秒/含交付检查107.977秒，Transformers4.54.1。
测试期间源码稳定，103份原有文件原字节保持。报告：`audit_reports/samsone_spri_loop_{validation,delivery}.json`。
