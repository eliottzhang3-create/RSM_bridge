# Samsone356M：baseline / MeSH R2M5，S2-only，gen + 0.1 choice CE

两份隔离实现分别复制原 `samsone356m_nonloop_stage2_from_released` 和 `samsone356m_mesh_l14_28x2_stage2_from_released`。旧训练和评测代码保持。只在本地准备代码，通过 GitHub 同步后在远程 Linux 使用已有权重、S2 manifest、音频和 GPU。

| 实验 | package / 提交脚本前缀 | schema / stage | 模型 |
| --- | --- | --- | --- |
| baseline | `samsone356m_nonloop_stage2_from_released_choice_ce01` | 473 / `NONLOOP_DIRECT_S2_CHOICE_CE01` | 原生32层，各执行一次；无新增参数 |
| MeSH R2M5 | `samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01` | 474 / `MESH_R2M5_DIRECT_S2_CHOICE_CE01` | 32物理层、47逻辑调用、5槽、6个router，新增28,830参数 |

MeSH 精确沿用原始初始化（不是 aggressive 或四槽 SAFER）：`layers[:13]` → `layers[13:28]` 两遍 → `layers[28:32]` → 一次 final norm/head。`m0=h_emb`，其余四槽零；六router权重全零，原bias、全槽加性写入、各轮入口query、执行顺序与原实现逐字节相同。所有槽可写，每次forward重建memory，全程反传。

## 损失与候选字母

每个实际 microbatch 使用 `loss = loss_gen + 0.1 * loss_choice`：

- `loss_gen` 完整保留 native HF causal shifted CE：所有有效答案 token（包括正确字母、`)`、正文及 EOS）求 token 均值，prompt/audio/padding 不监督。
- `loss_choice` 为样本均值。S2每题恰有四个选项，使用原始 `gold_option_index` 作为唯一标签，重复选项正文不增加正标签。集合 C 对应裸小写 `a,b,c,d`，由官方 tokenizer 和 prune map 推导、验证为四个不同单token（当前pruned ID为55/56/57/58）。带前导空格的字母是其他token，不能替代。
- 原有 prompt 与 response 分开分词，prompt尾部精确为 ` answer: `。根据有效 response mask 定位每个样本的第一个答案标签位置 `p`，从同一次完整forward的 `logits[p-1,C]` 计算四分类 CE。此位置尚未看见 gold 字母或后续正文。仅添加metadata，不改prompt、选项顺序、gold、原序列或mask，不增加模型参数或额外forward。
- 两项先在 microbatch 内各自取上述均值，再沿用此前的实际 microbatch 均值、活跃 rank 均值。空rank的dummy为零贡献，尾批不丢弃。不会改成整个update的token统一均值，也不会以Choice CE替换原字母完整词表CE。

同一readout满足 `letter_ce = choice_ce + (-log P(C))`。`formal/metrics.jsonl` 每次更新保存 `loss_gen`、`loss_choice`、`loss_choice_weighted`、`loss_total`（原`loss`也是总目标），并保存：

| 字段 | 含义 |
| --- | --- |
| `letter_ce` | 首字母完整词表CE，micro内按样本均值 |
| `neg_log_p_choices` | `mean(-log P(C))`，不是 `-log(mean(P(C)))` |
| `p_choices` | `mean(P(C))` |
| `choice_accuracy` | 限制在四候选中的准确率 |
| `full_vocab_letter_accuracy` | 完整词表argmax等于正确字母的比例 |
| `full_vocab_valid_letter_rate` | 完整词表argmax落入C的比例 |
| `letter_identity_abs_error` | 每样本恒等式绝对残差的均值（FP32舍入量级） |
| `loss_samples`, `loss_target_tokens` | 该update跨rank/micro的实际样本数、有效答案含EOS token总数；排除dummy/padding |

诊断值按目标相同的micro/rank权重聚合，两个计数字段则直接求总和。MeSH继续保留六router的有效token概率、熵、计数。上述accuracy为训练teacher-forcing诊断，不能当作自由生成评测分数。

## 固定训练配方

默认原发布checkpoint：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。严格加载全部权重，转FP32，不读取项目Stage1 checkpoint；优化器、调度、seed、数据游标均从零开始。默认S2目录：`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`。

| 参数 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32层及final norm | 1e-6 | 5e-5 | 5e-6 |
| routers（仅MeSH） | 1e-6 | 1e-4 | 1e-5 |

S2两epochs、seed1234、严格8 GPU × micro4 × GA4 = GBS128；5%线性warmup接cosine，跨两轮连续。32层LM和Projector首步训练，MeSH六router同时训练；Whisper/pooler保持eval，SEP和tied embedding/head冻结。FP32参数/激活/梯度/Adam moments，dropout0，无AMP/TF32/Scaler、无KV、无activation checkpoint，裁剪1，原AdamW分组/WD不变。候选字母虽由冻结head输出，Choice CE仍可通过head反传到LM和Projector。

沿用原native SoundFile→逐声道16k→mono→首30秒/右补480000→Whisper50，完整原始S2题选/答案/EOS、右padding/context8192、不设500-token上限、不截断。动态按实际N计算步数，无放回、不补样本、不跨epoch拼尾。历史N=272824时每轮2132、总4264、warmup214、尾批56；以远程实际seal/准入输出为准。

CPU预检只核sealed metadata/text，不在登录节点全量扫描音频。保留shared-first后台raw音频staging、完整后在optimizer边界全rank切换、两轮共用私有tmpfs、最长micro4/GA4两临时更新探针及模型/RNG还原。探针不过不会自动降batch或换精度。新私有前缀分别为 `samsone356m_choice01_baseline_` 和 `samsone356m_choice01_mesh_`。

## 同步与分别提交

在本地审阅 `sync_files.txt`（包含两新包、共享依赖、来源/测试/报告、RM），通过现有Git流程同步；本实现不会自动git提交/推送。在远程仓库根目录完成拉取后，分别提交，两个命令是独立8卡任务。

baseline：

```bash
bash code/RSmol/run_samsone356m_nonloop_stage2_from_released_choice_ce01_3090.sh --check-args
bash code/RSmol/run_samsone356m_nonloop_stage2_from_released_choice_ce01_3090.sh
```

MeSH R2M5：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01_3090.sh
```

`--check-args`纯参数预览，不加载资产/提交任务；`--preflight-only`只跑CPU准入。正式入口通过CPU准入后才一次 `vc submit` 到pdgpu-3090，8GPU/64CPU/256G/1node，沿用原镜像、mellow_c8204d8/Transformers4.54.1。两个输出route、index-cache、日志、job名前缀和tmpfs独立。

默认输出分别为：

- `$BASE/outputs/RSmol/samsone356m_nonloop_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1/formal_<timestamp>/formal/`
- `$BASE/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1/formal_<timestamp>/formal/`

`BASE=/hpc_stor03/sjtu_home/jinwei.zhang`。保存节点为每1000步、warmup终点、两轮边界/末步，保留三关键断点及最近两普通断点。历史N对应最终 `checkpoints/model--step-4264.ckpt`。完成以完整2N样本覆盖和 `training_report.json` PASS / `TRAINING_PASS` 为准。

首次运行不传resume。断点恢复仅接受**本实验自己的新schema/route/完整数据代码环境合同**和原outer root下的未完成checkpoint；恢复完整模型、Adam/moments/next LR、游标、各rank RNG及metrics前缀。旧CE-only或另一个架构的checkpoint均拒绝，不能作为这次实验的resume；`--checkpoint`仅允许原发布权重同内容的路径别名。

```bash
# 用所选实验自己的脚本；下面路径需替换为该实验真实中断文件。
bash code/RSmol/run_samsone356m_nonloop_stage2_from_released_choice_ce01_3090.sh \
  --resume-checkpoint /absolute/path/to/baseline/formal/checkpoints/model--step-1000.ckpt
```

两个训练的正式评测适配不在本次范围内；新schema不能直接使用旧checkpoint专用的eval入口，后续应按各自最终checkpoint单独适配。

## 本地验证与限制

逐个完成baseline、MeSH的完整离线CPU/Gloo验证，再进行两实验交叉验证，证据见 `audit_reports/samsone356m_choice_ce01_{baseline,mesh}_validation.json` 及 `..._delivery.json`。覆盖独立损失/全梯度参考、alpha0退化、首标签前一位置、四候选限定梯度、真实tokenizer/prune/native mask、原文序列不变、多样本变长padding和未来答案无泄漏、960规格meta库存、全部LR、双rank实际micro/空rank/尾批、两epochs及完整Adam/RNG断点续训、最长探针还原、严格BF16来源fixture和实际Bash入口零/一次mock提交。`parent_sources.json`保护旧来源，`rm_before.json`记录历史字节保留。

本地仅有核心代码；使用明确标注的tiny模型、encoder/features、发布权重结构、S2/WAV和conda/vc夹具。真实发布权重、完整S2音频、CUDA/NCCL、3090显存/吞吐、生产训练收敛及最终准确率必须远程验证。本次未访问远程或提交生产任务。
