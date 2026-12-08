# Samsone356M / MMAR 听觉专家头定位

依据 [Are Audio-Language Models Listening? (arXiv:2603.06854)](https://arxiv.org/html/2603.06854v1) §3、§4.1：在校准集按各头音频注意力质量与正确性的 Pearson 相关系数绝对值，全局选 Top-K，再统计所在层。本包交付定位和独立验证，不进行 steering 或训练。它是该方法在 Samsone356M/MMAR 上的迁移实现，未发现可核验的作者实现仓库入口。

## 固定协议

- 仅原发布 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。复用原 `samsone356m_eval.model.construct` 完整 strict 加载，加载阶段逐值 FP32 核验，再全模型转 BF16；推理为 BF16/eval/frozen/inference_mode/batch1，无 AMP、TF32、训练、循环、KV cache。原生内部稳定计算保留。
- 32 个不同物理层，hidden=960、15 query heads / 5 KV heads、每头64维。分析共480个 query heads；同一个 KV head 的三个 query heads 分别计数。
- 题面严格为原问题和原序选项：`question.strip() + ' ' + ' '.join('a) ...', 'b) ...', ...)`，经 Samsone 原生 lowercase/ASCII 等规范化，再追加精确的 ` answer: `。不添加 reply-only 指令、聊天模板、EOT、固定256补齐或 GT。空槽和原字母编号保持。
- SoundFile float32 解码，各声道重采样16k再mono，首30s或右补480000，原Whisper-tiny/pooler50 token与projector、学习SEP。序列零基：SEP=0、audio=1..50、SEP=51、text=52起。
- 单卡 RTX3090、8CPU、32G、1节点、1进程。现有镜像与 `mellow_c8204d8` 环境；不安装或联网下载依赖。

本地Windows仅开发核心代码；GitHub中转；生产权重、MMAR、输出及GPU执行留在远程Linux。

## 输入与划分

默认 metadata：`/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAR/MMAR-meta.json`；音频：同目录 `mmar-audio/`；官方 scorer 文件只作来源审计，不运行自由生成评分。

先审计完整1000题及四类43/404/412/141，再复用已确认的 `filter_unmatched_gt_v1`：合法两选项等保留，仅排除GT无法唯一匹配合法原选项的记录。完整原记录与排除原因保存在manifest。实际有效数M由本次审计决定，不硬编码995，不按答对或静音结果筛题、不补题。标签准确率不称为官方自由生成MMAR分数。

按 canonical 音频路径整组、seed1234，贪心平衡四类与总题数，目标60% calibration /40% evaluation；保存实际比例、各类计数和IDs。同一路径不跨集合；不同路径的相同内容不在本实验的去重保证范围。`/mnt/cloudstorfs/sjtu_home/jinwei.zhang` 与 `/hpc_stor03/sjtu_home/jinwei.zhang` 做严格前缀规范化。准备阶段只解析/必要存在性检查，不解码全库或做音频内容SHA。metadata/scorer/配置/BPE/权重/源码身份仍记录。

60/40、种子、随机对照与bootstrap次数是本项目预设；论文未提供可直接重建的完整校准集规格。

## 采集与统计

每题原音频与匹配静音各一次无cache prefill；首个未完成题额外做少量只读观察诊断。静音在原生mono/crop/pad后将波形置零，保留该题mask，再通过相同特征提取器/Whisper/pooler/projector。由于裁剪和补零对零波形保持为零，这与同长度零波形经过同前端一致；不清零audio embeddings，不复用忽略有效长度mask的固定静音缓存。

合法原选项槽对应的裸小写字母单token logits取argmax（并列按原槽顺序），产生预测与正确性y。只读取最后一个prompt位置，不自由生成。完整34111映射、实际prompt IDs和prefix布局均核验。

原生SDPA正式前向不改mask、不切eager、不要求返回全注意力矩阵。只读hooks取得真实Q/K投影、RoPE和原生内部mask，用真实BF16 post-RoPE Q/K在FP32重建最后query的softmax行，分母为全部合法可见keys，求audio=1..50的总质量a。该FP32测量是注意力公式的重建，不声称与融合SDPA内部舍入逐位相同。生产不保存S×S矩阵。注意力质量保存原始FP32求和，边界检查仅容许1e-6上界浮点舍入，不裁剪观测值。

在calibration上计算rho=Pearson(a,y)，全局按abs(rho)选头，默认K=20为主，10/30敏感性。负相关保留；相同abs(rho)按layer/head零基序稳定排序。无方差头/单类别标签标为未定义，不能凑K；分母为零时听觉分数不可计算。

按层报告n、n/15、n/K、正负头数、sum(abs(rho))。主表按n降序、相关强度降序、层号升序排列，计数相同仍视为并列含义。层号同时提供零基`layer_index`和人类`layer`1..32；`head_index`为0..14。所有32层保留，不预设Top-M层或连续区间。

evaluation只使用冻结的校准rho与集合：A_spec=sum(rho*a)/sum(abs(rho))。报告正确性AUC；1000组同K随机有效头集合使用各自calibration rho作相同加权；报告随机AUC分布、p95、尾部比例（不是置换检验p值）。比较原音频/静音预测改变组与不变组的听觉分数，报告差值和置信区间。

calibration按录音路径整组bootstrap2000次，每次重选Top-K，报告头入选频率、层计数95%区间、层至少一个头入选频率、与主集合的Jaccard。evaluation也按路径bootstrap2000次，估计AUC和改变组差值区间。记录所有有效/请求重采样次数；类别和按calibration文本长度四分位划分的诊断仅描述，不另挑最优头集。

`scientific_status=SUPPORTED_ON_HOLDOUT`表示主K的AUC高于随机头AUC p95且改变组平均分数较高，是预设的两项描述性支持条件；置信区间同时报告。否则`NOT_ESTABLISHED`，仍可正常完成测量。该状态不等于因果证明或跨数据集泛化。

## 同步和提交

本地仓库根目录PowerShell，审阅后提交所列文件：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mmar_audio_specialist_heads/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M MMAR BF16 audio specialist head discovery"
git push
```

远程Linux仓库根目录：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mmar_audio_specialist_heads_3090.sh
```

入口先CPU检查环境/完整BPE/输入及模型加载，成功后仅调用一次vc。提交前claim独立输出，GPU重新核对相同身份。`SUBMITTED`仅表示提交成功。实际GPU执行完成后自动进行统计和PNG/SVG绘图。

只预览参数不读取资产、不申请GPU；或只做CPU准入：

```bash
bash code/RSmol/run_samsone356m_mmar_audio_specialist_heads_3090.sh --check-args
bash code/RSmol/run_samsone356m_mmar_audio_specialist_heads_3090.sh --preflight-only
```

预览默认无Torch依赖。各阶段有即时flush日志，提交报告在`code/RSmol/log/samsone356m_mmar_audio_specialist_heads/*.submission.json`，GPU外层日志同目录。提交报告含vc stdout/stderr和准入失败原因。

## 输出与恢复

默认远程输出根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mmar_audio_specialist_heads_bf16_1gpu3090_v1/
  run_config.json
  input_manifest.json
  observations.jsonl
  controls.json
  extraction_report.json
  analysis_report.json
  analysis/<analysis-id>/
    analysis_config.json
    summary.json
    head_scores.csv                  # 480头，含全局排名/方向/入选与稳定性
    topk_heads.json                  # K10/20/30精确头集合
    layer_ranking.csv               # 主K的32层排名
    layer_ranking_all_k.csv         # 三种K的96行统计
    per_item_scores.csv
    bootstrap_layer_counts.json
    random_auc.json
    head_correlations.{png,svg}
    layer_counts.{png,svg}
    layer_stability.{png,svg}
```

默认输入清单单独位于`/hpc_stor03/sjtu_home/jinwei.zhang/data/samsone356m_mmar_audio_specialist_heads_bf16_1gpu3090_v1/manifest.json`。

每题完整原音频/静音pair校验后一次fsync落盘；未结束pair重算，已完成pair复用。partial尾先备份后修复；完整坏行、错题号/槽位/身份直接拒绝。源或身份真变化输出具体字段差异旁路文件，保留原manifest和owner；不能用旧实验输出目录。

中断后保持同版本代码、同参数，再运行上述提交命令，仅补缺失题。全部题完成后同命令不会新增题目推理，但仍会加载核对；仅重做统计建议直接CPU运行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone356m_mmar_audio_specialist_heads/run.sh analyze
```

`analyze`只读已经保存的manifest/observations，不加载模型、Torch、音频或远程原始数据。可用`--ks 10 20 30 --primary-k 20 --bootstrap-repeats 2000 --random-repeats 1000`调整CPU统计；不同设置/分析源码生成不同analysis-id，不修改原始采集。

`extraction_report.status=EXTRACTION_PASS`且rows_completed=rows_expected才表示采集完成；`analysis_report.status=ANALYSIS_COMPLETE`表示统计完成，再单独读取scientific_status。观察开关/重复的数值比较只记录diagnostic，不设置跨后端数值硬门槛；正式前向NaN/Inf、形状、布局、原生层轨迹或参数对象异常仍停止。

## 本地验证范围

`tests/validate_samsone356m_audio_specialist_heads.py`使用已有依赖执行CPU验收：真实native32/960/15:5 BF16（测试MLP缩小）、真实Whisper4/384（测试FFN缩小）、完整官方tokenizer、真实立体声WAV重采样/前端、独立完整QK/RoPE/GQA/eager对照、只读hooks与异常清理、原生题面/空槽、MMAR1000合成来源/GT/分组划分、负相关和独立验证、退化统计、partial/坏行/恢复、实际Bash入口以及零/单次vc编排。

真实远程checkpoint、正式MMAR、CUDA/3090和vc服务本地不可用，相关执行测试为明确夹具，不把CPU验收称为生产GPU通过。不修改共享vendor或已有训练/评测/敲除路线，不自动git提交、安装依赖或提交远程作业。
