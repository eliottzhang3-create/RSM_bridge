# Samsone 原生 BF16 内部分析：8×3090

四类实验共用隔离的 `samsone_analysis` 运行层，提供八个独立提交脚本。沿用成功完成 MMAU/MMAR 的 `samsone_stage1` 原生模型构造和 SoundFile 音频入口；不修改已有 Samsone 推理/评测或 Mizar 实现。不训练、不自动安装环境、不自动提交 Git。

## 固定协议

* 完整 `samsone_134m_model_bf16.ckpt`：Whisper、projector、学习 SEP、30 层 LM 全量严格加载；CPU FP32 校验权重后，全部模型参数转成 **BF16 驻留、BF16 前向**，无 AMP。音频解码、重采样及 Whisper 特征提取为原生 CPU FP32，进入编码器前转 BF16。
* 复用 `mellow_c8204d8`，每个实验单独申请 `pdgpu-3090 / 8 GPU / 64 CPU / 256G / 1 node`，原镜像。仅 `vc submit` 分配的节点运行模型。
* SoundFile/libsndfile 解码，torchaudio tensor resample 16k，各声道先重采样后 mono，首 30 秒/右补零至 480000，原 Whisper 特征和 50 个音频 token。无 TorchCodec、FFmpeg、Mizar 32k/fixed20 路径。
* 从原生公开调用截取 `lm.generate(inputs_embeds=..., attention_mask=...)` 的真实 prefix。题面使用原完整 question/options，原生 lowercase/ASCII 规范化后精确追加 **` answer: `**，不追加 `<|endoftext|>`，不固定 prompt256，不注入 PAD17。不会把旧 manifest 的 Mizar token IDs 当作 Samsone 输入。
* 单音频布局为 `[SEP@0][audio@1:51][SEP@51][text@52:]`；文本长度动态，读出最后一个 prefix 位置。保留原生 attention mask。分析做一次 prefix 因果前向，关闭 KV cache，不生成答案；每 rank 验证与启用 cache 的原生 LM prefill logits 完全相同。
* MMAU/MMAR/ReasonAQA MCQ：比较 `answer: ` 后的单个 **裸小写字母** token，无前导空格、括号、正文或答案 EOS。ReasonAQA 原 yes/no 类保留 `yes`、`no` 两个原候选，不改写成选择题。
* 候选从完整 34111 词表的 FP32 `log_softmax` 取值；概率由这些值进行 FP64 exp。a–f 的原 ID 81–86 对应 pruned ID 55–60；yes/no 对应 8535/3940。不会只在候选之间重新归一化。
* 原选项槽位和顺序不变，MMAR 空槽为 null、不参加 argmax；并列取原序第一个有效槽。原未匹配 GT 的五题仍计入 MMAR1000 分母、判错，tracing 筛选记为 `unmapped_gold`。
* eval/no_grad、seed1234、TF32 off。BF16 原始状态不先转 FP32 再假称 BF16；汇总和 CKA 的转换分别明确记录。

## 实验与原样本

| 实验 | 样本 | 条件 | 核心输出 |
|---|---|---|---|
| CKA | 原冻结100，MMAU/MMSU/MMAR/ReasonAQA 各25 | 全30层 | 三视图特征、6个30×30矩阵、100次置换 null、热图/相邻层曲线 |
| 单层消融 | MMAU1000、MMAR1000分别独立 | baseline + 分别跳过2…29 | 每条件逐题字母 likelihood、accuracy、分组、相对 baseline 变化/翻转 |
| 三层窗口 | MMAU1000、MMAR1000分别独立 | baseline + `[6,7,8]`…`[25,26,27]` | 同上；20个独立窗口，不累积删除 |
| 静音恢复 | ReasonAQA 原固定5000池新选500；MMAU/MMAR各筛全1000 | clean、静音；每层独立恢复所有文本位置 | 筛选记录、原始状态、逐题RR、分组曲线/CI、概率、热图、gap敏感性 |

默认只读取已经用于最终 Mizar 实验的旧 manifest 作为原题目/选项/GT/音频引用元数据，不调用旧模型、旧预处理、旧筛选输出或旧隐藏状态缓存，也不要求旧训练源码 SHA 一致：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/mizar_prune_calibration100_seed1234_v1/manifest.json
/hpc_stor03/sjtu_home/jinwei.zhang/data/mizar_mmau1000_letters_eot_v1/manifest.json
/hpc_stor03/sjtu_home/jinwei.zhang/data/mizar_mmar1000_letters_eot_v1/manifest.json
/hpc_stor03/sjtu_home/jinwei.zhang/data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json
```

CKA 保留原100题 ID/顺序/音频来源。MMAU 三组为 perception331、semantic230、reasoning439，使用原27小类映射；MMAR 为 Signal43、Perception404、Semantic412、Cultural141。不是用 sound/music/speech 替代 MMAU 三组。

如旧 manifest 实际在另一位置，可对每条提交命令追加 `--source-manifest /绝对路径/manifest.json`。ReasonAQA 必须提供**原固定5000题的 prepared pool**，含 `prompt/choice_bodies/gold_index/audio_ref`；不接受 Mizar 已选500题，也不会自动抽另一批5000。旧 EOT 仅从已知末尾剥离，优先取 `source_prompt`，再使用 Samsone 重新 tokenize。原始文件和编码 bytes 读取路径不变，parquet 只预读本进程需要的音频条目；不使用旧 waveform SHA 代替新的16k输入。

CKA 在 **block 原始输出、最终 LM norm 之前**采集：audio_mean 只含位置1…50；valid_text_mean 含全部有效文本（包括 answer cue）；answer_readout 为末位置。各 rank 先保存 FP32 pooled `[30,3,576]`，合并成三个 `[30,100,576]` 后 CPU FP64 计算 standard/debiased linear CKA，不平均各 rank 的 CKA。debiased 允许负值。`metrics.py` 原样复制自 `mizar_layer_cka/metrics.py`。

跳层在整个 block 上实现 `h_out=h_in`，作用于全部 token，保留原物理层 ID/RoPE；每次前向恢复完整30层。每个 rank/条件用实际 prefix 比较删除路由与“全30层执行、目标层输出换成输入”的独立参考，并验证 baseline 恢复。单层两任务共58000条评分，三层两任务共42000条评分（不含额外对照前向）。八卡完成同一条件后同步再进入下一条件。

Tracing 的静音是 **480000 个 FP32 零样本，经同一个 Whisper frontend/encoder/projector**；只用其50个 audio token 替换 clean prefix 的音频位置。SEP 和文本输入保留，不把音频 embedding 直接置零。clean 保存全部 `[30,T_i,576]` 原始 post-block 文本状态，BF16 不池化；每个 layer 从同一个静音 prefix 重新完整执行30层，只在该层输出替换文本位置。

合格条件严格为 clean 正确、静音错误、`Pclean>Psilence`。ReasonAQA 扫描原完整5000，按 Random(1234) 对原池索引打乱后的**全局顺序**取前500个合格题，再按原池顺序输出，不按 GPU 完成顺序或概率排名选择；不足500时 `INSUFFICIENT_QUALIFYING`，保留筛选证据，不补抽。MMAU/MMAR 使用全部合格题；零题时 `NO_QUALIFYING`，不执行 patch。可用 `--stage select` 只筛选，随后去掉此参数复用同一结果继续。

`RR=(Ppatched-Psilence)/(Pclean-Psilence)`，对每题比值等权求均值，不加 epsilon、不 clip。输出 median、5/25/75/95% 分位、2000次按题 bootstrap 的95%CI、负值/>1计数及多阈值 gap 敏感性；不将 pooled 概率之比当作平均RR。每 rank 验证 capture 不改 logits、layer0 文本输入恢复等于 silence、layer30 恢复后全词表 raw logits 等于 clean、重复 capture 原始状态完全相同；每个已选题的 layer30 也验证全词表 raw logits。只有派生 FP64 exp 比较容许8 ULP，raw logits/状态仍要求精确相等。

## 同步与提交

先按本目录 `sync_files.txt` 将完整代码经 GitHub 同步到远程仓库。以下均在远程仓库根 `/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM` 执行；脚本先做原环境功能检查和原题清单校验，失败不提交。完整 checkpoint 的严格加载和实际 BF16 对照在分配的 GPU 节点执行。

```bash
# 1. 原冻结100题，30层 CKA
bash code/RSmol/run_samsone_layer_cka_8gpu_3090.sh

# 2. 单层消融，各自 baseline + 跳过第2～29层
bash code/RSmol/run_samsone_layer_ablation_mmau_letters_8gpu_3090.sh
bash code/RSmol/run_samsone_layer_ablation_mmar_letters_8gpu_3090.sh

# 3. 三层窗口，各自 baseline + [6,7,8]～[25,26,27]
bash code/RSmol/run_samsone_mmau_triplet_ablation_8gpu_3090.sh
bash code/RSmol/run_samsone_mmar_triplet_ablation_8gpu_3090.sh

# 4. 静音恢复 tracing：ReasonAQA500、MMAU/MMAR全部合格题
bash code/RSmol/run_samsone_reasonaqa_tracing500_8gpu_3090.sh
bash code/RSmol/run_samsone_mmau_tracing_8gpu_3090.sh
bash code/RSmol/run_samsone_mmar_tracing_8gpu_3090.sh
```

每条后面追加 `--check-args` 可只看路径、协议及完整 `vc` 参数，不导入模型、不读权重/数据、不提交。每条是一个独立8卡作业；没有单条脚本在同一8卡资源上并发跑八项。

默认 checkpoint 为 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt`，tokenizer/config 为 `.../models/SmolLM2`，Whisper 配置随已有第一阶段包交付。通常不需要覆盖；支持 `--checkpoint`、`--text-model-dir`、`--whisper-dir`。可用 `SAMSONE_CONDA_ENV` 更换已存在的环境，不自动装包。

## 输出、续跑与绘图

每个实验拥有独立目录：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone_cka_calibration_native_bf16_8gpu3090_v1/
  samsone_ablation_mmau_native_bf16_8gpu3090_v1/
  samsone_ablation_mmar_native_bf16_8gpu3090_v1/
  samsone_triplet_mmau_native_bf16_8gpu3090_v1/
  samsone_triplet_mmar_native_bf16_8gpu3090_v1/
  samsone_tracing_reasonaqa_native_bf16_8gpu3090_v1/
  samsone_tracing_mmau_native_bf16_8gpu3090_v1/
  samsone_tracing_mmar_native_bf16_8gpu3090_v1/
```

对应的新 native manifest 位于 `/hpc_stor03/sjtu_home/jinwei.zhang/data/<同名目录>/manifest.json`。`--output-dir` 和 `--manifest` 可分别覆盖，输入清单必须在输出目录之外。

* 共有：`analysis_report.json`、`run_config.json`、`torchrun.log`、`ranks/rankXX/{model_report,controls_*,progress,done}.json`；失败附 `failure_*.json` 和 worker `error.json`。
* CKA：`pooled_features.npz`、`cka_matrices.npz`（实际矩阵及 null mean/std）、`cka.csv`、`row_map.json`、`plots/`。
* 消融：`baseline.jsonl`、`drop_*.jsonl`、`accuracy.csv`（总数/正确数/原分母accuracy/分组/paired flips/delta）、`plots/`。
* Tracing：`screening.jsonl`、`selection.json`、每层 `patch_XX.jsonl/rr_XX.jsonl`、`restoration.csv`、`probabilities.csv`、`gap_sensitivity.csv`、`rr_matrix.npy`、`row_map.json`、`plots/`。
* `cache/` 按题保存 native BF16 prefix/attention mask 和合格题全部BF16 clean文本状态；保存全部合格中间状态，ReasonAQA 可能多于最终500个。文本T=256时，500题原始状态约4.12GiB、1000题约8.24GiB，实际随有效文本长度变化。

相同命令重新提交可补齐缺失的逐题行，再重新合并和绘图；只对未完成尾行先备份 `.partial-*.bin` 再恢复边界。完整坏行、重复/错分片、进度超过持久化行数、缓存内容损坏、不同 checkpoint/输入/代码/配置/环境版本混用同一输出均拒绝。摘要仅用于本实验续跑配对，不是旧训练源码准入门槛。勿删除旧 Mizar 结果来重跑这些实验。

matplotlib 可用时生成 PNG+SVG；缺少时保留全部数值结果并在报告记 `plots.UNAVAILABLE`，不自动装包。已有结果可单独重新绘图：

```bash
bash code/RSmol/samsone_analysis/run.sh plot --method cka --task calibration
bash code/RSmol/samsone_analysis/run.sh plot --method tracing --task mmau
```

`SUBMITTED` 仅代表排队成功。最终以 `analysis_report.json` 中 `PASS`（或明确的 `SELECTION_ONLY_PASS/NO_QUALIFYING/INSUFFICIENT_QUALIFYING`）和完整逐题覆盖为准。

## 本地验证范围

`tests/validate_samsone_analysis.py` 最终 **49/49 本地 CPU 回归通过，无skip**，联合原第一阶段/完整评测回归：真实 CPU BF16 30层小 Llama eager/SDPA、原 AudioLM/projector/public prefix、所有跳层参考/恢复、原始CKA视图、静音/patch对照、真实完整官方 tokenizer/pruning IDs、全量合成1000题计数/分组、筛选/统计/缓存/续跑、真实 Bash 八入口与引用路径。另用八个新 CPU 进程执行生产 worker 循环及真实 Gloo collective，覆盖1000题筛选、3题×30层 patch、空rank和完整重跑。该联调中的模型/CUDA是明确夹具；Windows CPU Torch 无 libuv，测试直接配置 rank env 启动，生产 Linux torchrun 不变。

测试的小encoder/特征/模型tokenizer和全量合成cohort明确为夹具；原第一阶段另覆盖真实音频解码/重采样/Whisper frontend。本地没有 matplotlib，已验证保留完整数值输出并返回 `UNAVAILABLE` 的路径；实际 matplotlib 图像尚未本地生成验收。验证报告见 `audit_reports/samsone_analysis_validation.json`，保留中间失败及修正边界。

生产 checkpoint/真实样本/CUDA BF16/八卡 collective 尚未在本地执行，需由远程提交确认。不将本地 CPU 验证或用户此前 FP32 评测成功当作这八项 GPU 实验已通过。
