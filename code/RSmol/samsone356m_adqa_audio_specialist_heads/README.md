# Samsone356M / ADQA 听觉专家头定位

本包从 `samsone356m_mmar_audio_specialist_heads` 复制隔离，沿用 [arXiv:2603.06854](https://arxiv.org/html/2603.06854v1) §3、§4.1 的定位与验证方法。仅分析原发布356M模型；不调用已有三模型ADQA完整生成评测器，不训练或steering。模型权重、ADQA音频和正式输出留在远程Linux，本地Windows维护核心代码，经GitHub中转。

## 固定模型与计算

- 权重 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，复用原356M完整strict构造器，先逐值FP32加载核验，再转BF16。正式BF16/eval/frozen/inference_mode/batch1，无AMP/TF32/训练/循环/cache；保留原生内部稳定计算。
- 32物理层、hidden960、15 query heads /5 KV heads，每头64，共480个query heads。原RoPE、34111裁剪词表和embedding-head绑定保持。
- 单节点、**1×pdgpu-3090、8CPU、32G、单进程**。原镜像和`mellow_c8204d8`环境，不安装或下载依赖。登录节点当前base环境不影响入口激活既有运行环境。
- 题面严格为 `原问题 a) 原选项 b) 原选项 ...`，保持原顺序及空槽，经Samsone原生lowercase/ASCII等规范化，再追加精确 ` answer: `。无reply-only句、chat模板、EOT或固定256补齐。GT不进入prompt。
- 采集位置是生成前最后一个prompt token，即 `answer:` 后面的**末尾空格token**，不是冒号。取其query到音频50个key位置的注意力总质量。序列零基：SEP0、audio1..50、SEP51、text52起。
- 原生SDPA和二维输入mask不改写；只读Q/K hooks取得真实投影及RoPE，以实际BF16 post-RoPE Q/K在FP32重建最后query的softmax行。分母覆盖全部合法可见keys，SEP不计入audio。重建值不回写模型，不开启output_attentions切后端，不保存S×S矩阵，也不声称逐位等于融合SDPA内部舍入。
- SoundFile FP32，各声道16k后mono，首30s或补480000，经原Whisper/pooler50/projector与两个learned SEP。每题原音频/静音各一次无cache prefill；静音将该题mono/crop/pad后的波形置零，保留原mask再经同前端/encoder/projector。主体2M次，首个未完成题少量观察诊断；M=3000时约6000次。

## ADQA输入与GT审计

默认数据集根 `/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA`，默认JSONL为其`eval.jsonl`。`--dataset-dir`覆盖时，未显式指定的metadata自动为该根下`eval.jsonl`。

来源：[Harland/ADQA-Bench数据说明](https://huggingface.co/datasets/Harland/ADQA-Bench/raw/main/README.md)。要求完整3000条原始JSONL、唯一非空ID，按物理行序处理。字段为`id/audio_path/question_text/answer/multi_choice`，保留全部额外metadata。

`audio_path`相对于ADQA根，例如`eval_audios/eval_0001.wav`，不会再次拼接eval_audios。拒绝绝对路径、上级目录、Windows反斜杠/盘符和解析后越界、缺失或空音频。准备只做metadata和必要路径/非空检查，不全库解码或做音频内容SHA。manifest逐题只存解析后的**数据集相对音频路径**，作为录音分组身份；另外绑定规范化的数据集根，防止外部共享metadata下切换数据根后混用结果。实际处理题目时再解析当前挂载绝对路径。两种已知home别名只按严格前缀规范化。metadata、完整配置/BPE、checkpoint和源码仍有摘要身份；不同路径同内容音频不在去重保证范围。

支持2～5个原始字符串槽，至少两个非空有效选项。空槽保留编号。重复干扰项原样保留：如公开数据中的`None/None/Unreleased stop/Fully released`，GT为唯一的Fully released时保留。不能直接沿用完整ADQA生成评测器“所有选项正文都必须不同”的验证规则，也不调用其全量音频hash准备流程。

GT沿用MMAR已确认的`filter_unmatched_gt_v1`映射：唯一规范化正文优先，其次明确原字母或一致的字母加正文。没有模糊语义匹配。GT无法唯一对应合法槽（含GT正文重复、未知、非文本等）保存完整原始行、物理行号及原因，排除后有效M重新计算，不按模型表现/静音筛题、不补抽。JSONL损坏、重复ID、坏问题/选项类型、路径或资产错误直接停止。全无合法GT时完整审计失败且零vc。

`source_audit`记录完整来源3000、唯一ID/音频路径数、原始槽数分布、筛后有效选项数分布。`gold_audit`记录M和全部排除行。标签准确率的分母为实际题集，不冒称ADQA官方完整3000自由生成分数；预测不复用已有FP32评测结果。

## 划分、选头与验证

seed1234，按解析后的相对录音路径整组，目标60% calibration /40% evaluation；尽量平衡有效选项数2/3/4/5及总题数，IDs在推理前封存。M=3000且路径独立时为1800/1200；同路径多题时以实际整组划分为准。`choice_count`是非空有效选项数，`slot_count`是原始槽数。

ADQA标准字段没有MMAR的四层级分类，报告按选项数量分组，不编造Signal/Perception/Semantic/Cultural。文本长度四分位边界只由calibration输入计算。若原metadata明确有字符串`category`或`source`，额外按该原字段报告并列出覆盖/缺失数；没有则不推断，超过100个不同值不展开成逐题统计。

合法原槽的小写单token标签next-logit argmax得到预测（并列按原序），与GT比较为y。只用calibration原音频的注意力质量a与y计算Pearson rho，全局按abs(rho)选Top-K，主K20，K10/30敏感性；负相关保留。常量头显式按取值范围判断，单类别标签/未定义相关性/听觉分母0如实报告，不凑K。观察原始FP32求和值不裁剪，仅容许1e-6上界浮点舍入。

层排名保留全部32层：n、n/15、n/K、正负相关头数、sum(abs(rho))，按计数降序、相关强度降序、层号升序展示，计数相同保留并列含义。不预设Top-M层或连续循环区间。

独立evaluation使用冻结的calibration集合和rho：听觉分数sum(rho*a)/sum(abs(rho))、正确性AUC、1000组同K随机有效头对照（各用其calibration rho）、原音频/静音预测改变组与不变组分数差。calibration录音组bootstrap2000次重选头，报告头频率/层入选频率/计数区间/Jaccard；evaluation录音组bootstrap2000次估计AUC与差值区间，保留有效/请求次数。

`SUPPORTED_ON_HOLDOUT`为主K满足预设的AUC高于随机p95且改变组平均分数较高；否则`NOT_ESTABLISHED`，仍可完成采集统计。随机尾部比例不是置换p值，完整区间同时报告。这是相关性定位，不是因果层重要性证明。ADQA来源包含部分MMAR，因此两套头/层排名的描述性比较不能直接称为完全独立的跨数据集泛化验证。

## 同步与提交

本地Windows仓库根目录，按清单审阅后提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_adqa_audio_specialist_heads/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M ADQA BF16 audio specialist head discovery"
git push
```

远程Linux：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_adqa_audio_specialist_heads_3090.sh
```

入口先CPU环境、JSONL/GT/路径、完整配置/BPE和完整模型准入，成功后只调用一次vc。GPU再核对相同身份，完成采集后自动统计和绘图。SUBMITTED仅表示提交成功。日志和submission JSON在`code/RSmol/log/samsone356m_adqa_audio_specialist_heads/`，有逐阶段/逐题即时flush日志。

预览和只CPU准入：

```bash
bash code/RSmol/run_samsone356m_adqa_audio_specialist_heads_3090.sh --check-args
bash code/RSmol/run_samsone356m_adqa_audio_specialist_heads_3090.sh --preflight-only
```

`--check-args`不读取远程资产、不导入ML依赖、不提交作业。指定其他数据位置可用`--dataset-dir /path/to/ADQA`，必要时另传`--metadata-json /path/to/eval.jsonl`。

## 结果、断点和CPU重分析

默认输入清单：`/hpc_stor03/sjtu_home/jinwei.zhang/data/samsone356m_adqa_audio_specialist_heads_bf16_1gpu3090_v1/manifest.json`。

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_adqa_audio_specialist_heads_bf16_1gpu3090_v1/
  run_config.json
  input_manifest.json
  observations.jsonl
  controls.json
  extraction_report.json
  analysis_report.json
  analysis/<analysis-id>/
    analysis_config.json
    summary.json
    head_scores.csv                  # 480头及相关性/方向/排名/稳定性
    topk_heads.json                  # K10/20/30精确集合
    layer_ranking.csv               # 主K20的32层排名
    layer_ranking_all_k.csv         # 三种K的96行统计
    per_item_scores.csv             # 含有效选项数/原槽数
    bootstrap_layer_counts.json
    random_auc.json
    head_correlations.{png,svg}
    layer_counts.{png,svg}
    layer_stability.{png,svg}
```

每题完整audio/silence pair验证后一次fsync，未结束pair重算。partial先备份再修复；完整坏行、错误题号/槽位/来源身份拒绝，真差异另存字段诊断，保留旧owner/manifest。中断后保持相同代码与参数，再用相同提交命令，只补缺失题。输出、manifest、log均与MMAR及已有ADQA完整评测分开。

全部完成后仅重做统计可用：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone356m_adqa_audio_specialist_heads/run.sh analyze
```

该命令只用已保存的manifest/observations，不加载Torch、模型或原始音频，也不要求原数据位置仍可用。可传`--ks 10 20 30 --primary-k 20 --bootstrap-repeats 2000 --random-repeats 1000`，不同设置或统计源码写入不同analysis-id，原始采集保留。

`EXTRACTION_PASS`且rows_completed=rows_expected为采集完成；`ANALYSIS_COMPLETE`为统计完成，再单独看scientific_status。观察开关/重复数值仅作diagnostic，不设跨后端数值硬门槛；正式NaN/Inf、布局、层轨迹或参数/tie错误仍停止。

## 本地验收边界

本包runtime/storage/admission文本与MMAR母本一致，原生prompt函数及相关系数/TopK/听觉分数/AUC/重采样核心函数AST保持；相同观测的两包rho/头集合/层表/随机对照另做差分验证。

CPU验证入口为`tests/validate_samsone356m_adqa_audio_specialist_heads.py`。沿用真实native32/960/15:5 BF16（测试MLP缩小）、Whisper4/384（测试FFN缩小）、完整官方tokenizer、真实WAV重采样与前端、独立QK/RoPE/GQA/eager参考；新增3000题合成JSONL、重复干扰项/GT歧义、空槽、2～5选项、相对路径/越界/缺音频/坏行/错覆盖、无音频hash、统计分组、实际控制流恢复与fresh无Torch重分析、Bash和单卡vc夹具。

使用已有本地依赖，不安装或联网。生产checkpoint/ADQA/CUDA/3090/vc服务仍为远程资产，本地相关编排测试为明确夹具，不声称生产分数/显存/吞吐通过。原MMAR、已有ADQA完整评测及训练/vendor不修改；本代理不自动stage/commit/push或提交远程作业。
