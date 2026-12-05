# Eureka-Audio-Instruct：三项 tracing 与 ReasonAQA5000 angular 计划

2026-12-05运行修复：分析所有原生外层/clean/silence/patch前向统一使用全有效二维mask，使no-cache和cache prefill保持相同SDPA因果分派；仍严格比较logits/状态。默认分析输出改v2、输入manifest保持v1，旧失败输出不覆盖。修复细节及提交命令见 [README](../eureka_analysis/README.md)，生产5090复跑仍待确认。

日期：2026-12-04。状态：已按本方案完成隔离实现，本地针对性CPU验证通过，尚未提交生产GPU。实际命令和结果路径见 [eureka_analysis/README.md](../eureka_analysis/README.md)。每项使用四张5090，取代PLAN.md中分析实验暂按四张3090的资源建议；以下保留实验设计和实现安排。

## 实验与资源

| 实验 | 完整输入池 | 实际分析样本 |
|---|---|---|
| MMAR tracing | 原 MMAR 1000，原顺序、空选项槽及四层级 | Eureka 自己筛选出的全部合格题 |
| MMAU tracing | 原 test-mini 1000，原顺序及三组映射 | Eureka 自己筛选出的全部合格题 |
| ReasonAQA tracing500 | 既有固定 5000 池及原三来源 | seed1234 原全局打乱顺序的前 500 个合格题，再按原池顺序输出 |
| ReasonAQA angular5000 | 同一固定 5000 池 | 全部 5000，不依赖 tracing 筛选或正确性 |

参考当前 `samsone356m_tracing/` 和 `samsone356m_angular/`。用户提及的三份旧 `_8gpu_3090.sh`，在当前仓库已改名为 `_4gpu_3090.sh`。

每项独立一次 `vc submit`：`pdgpu-5090 / 4 GPU / 32 CPU / 128G / 1 node`。四项若同时提交，总申请 16 GPU；实现也支持依次运行、复用四卡配额。

沿用镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和已有 `Eureka` conda 环境。四个 worker 在导入 Torch 前各绑定一张 scheduler 可见卡，各加载完整模型；Gloo 负责阶段协调和结果合并，不切分模型，也不使用训练 DDP。angular 每卡 1250 题；tracing 筛选分片、筛选后的 patch 分片分别固定并可恢复。

本地只修改核心代码，经 GitHub 同步；远程读取 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka` 和既有数据。登录节点只做 CPU 准备和提交。计算节点实测实际 GPU、BF16/SDPA、显存和音频路径，不根据登录节点的 CUDA 状态安排安装。

## 共享 Eureka 分析输入

复用已经远程试跑通过的 `eureka_audio` 权重加载、SoundFile 解码、官方音频计算及原生 chat template。模型是 Instruct，文本主干 Qwen3 为 28 层、hidden2048；Whisper-large-v3 和原 AudioNanoExpert 保留。BF16、两处 SDPA、eval/inference_mode、seed1234、TF32off，精度上下文与已有 Eureka runtime 一致。

原录音完整读取，经原生 mono→16k→补齐1280→mel→3000帧分块；音频位置数动态变化。保留音频在前、文本在后的 user 内容和 `enable_thinking=False`。不继承 Samsone 的首30秒、audio50、SEP、ASCII/lowercase 规范化、` answer: ` 或 Mizar 的 PAD17/256固定文本/EOT。

原清单只用作固定题号、顺序、分类、GT 槽和音频映射来源。尤其 ReasonAQA 旧 `prompt` 已被小写化：需从保留的 `original_record` 重建原问题/选项；MMAU/MMAR 使用原问题/选项字段或按 ID 对回原 metadata，不把已归一化 prompt 当原文。不读取其他模型的筛选结果、候选分数或隐藏状态。

分析拟固定使用裸小写选项标签，yes/no 题使用 `yes`、`no`。在原问题和有序选项后，MCQ 追加 `Answer with only the lowercase option letter.`，yes/no 追加 `Answer with only yes or no.`。均放在 user 文本内，不加 system，不含 GT。tracing 与 angular 使用完全相同的分析题面。

这是便于在助手起点读取候选概率的分析协议；完整生成 eval 仍用已有原生 QA 题面、512 新 token、原始回复和官方 scorer。分析准确率与官方自由生成准确率分开解释，不借本次适配改写 eval。

逐题验证每个候选在完整模板后均为独立的单个普通 token，且追加候选不改变已有 prefix 的 token 边界；大小写、空白和实际 ID 明确保存。遇到多 token 或边界变化直接报告，不能只取首 token。保持原选项编号、null 槽、无效候选不参与 argmax、未映射 GT 留在完整筛选分母。并列沿用原第一个有效槽。

候选值从完整 **151936** logits 计算 FP32 log_softmax，再用 FP64 exp；不能先裁为 tokenizer 的151676项或在候选间重新归一化。分析不自回归生成，不施加生成时的 repetition penalty；512 上限不参与这四项分析。

## Qwen3 边界与静音干预

在外层 Eureka 已完成 Whisper/MoE 注入、实际调用 `model.backbone` 前捕获多模态 embeddings、mask 和位置。外层 CausalLM.forward 会重新用 input_ids 建 embeddings，不能直接把修改后的 inputs_embeds 传给它冒充干预；后续使用原 Qwen3 backbone 完整前向，保持原位置/RoPE/mask。

用 `token_type_ids==3` 识别音频位置。文本 patch 集合是所有其余有效位置，包含模板、音频边界符及助手起点；逐题保存位置列表。不能使用固定 text_start。正式分析 `use_cache=False`，每次完整执行 28 层。

静音按每题源音频的采样率、声道和样本数生成同形状零波形，通过同一原生处理、Whisper 和 MoE。验证 clean/silence 的重采样长度、补齐长度、mel 分块数、音频 token 位置和全部文本 token 一致，非音频 embeddings 相同；只替换音频位置的 embeddings。不是把 embeddings 清零。静音复用必须绑定足够的长度、分块和前处理身份，不能共用一个固定30秒静音前缀。

## 三项 tracing

筛选条件保持 `clean 正确 && silence 错误 && Pclean(GT)>Psilence(GT)`，由 Eureka 重新完成完整输入池筛选。ReasonAQA 不足500或另两项无合格题保留结果并明确结束；不补抽题、不降低条件。

每个入选题保存 `[28,T_i,2048]` 原始 BF16 post-block 文本状态，均在最终 RMSNorm 前。对 L1…L28，每层均从同一个 silence 输入独立完整重跑，仅把该层输出的全部文本位置恢复为 clean；音频位置仍为当前 corrupted 状态。不累计 patch，不跳层。

保持逐题 `RR=(Ppatch-Psilence)/(Pclean-Psilence)`，不加 epsilon、不 clip，随后等题权平均；保留分位数、2000次按题 bootstrap 95%CI、原组别、负值/>1频次及 gap 敏感性。子集 RR 不充当全量 benchmark 得分。

同作业首题验证原生 prefill 与 backbone 重放、capture 前后 logits/状态、重复采集、文本 h0 不变；每个入选题验证 L28 恢复的完整 raw logits 等于 clean。相同输入形状的这些对照独立于此前增量 cache 的 BF16 误差，不套用放宽门槛。正式分析无增量解码，也不需要每题重复 FP32 cache 诊断。

筛选阶段只保存候选概率和必要身份；确定 selection 后只对最终入选题采集完整状态。缓存按题或有界窗口读取，完成一题的28层 patch 后原子保存各层行；避免一次把本 rank 全部状态载入内存。恢复只补缺失行，完整性按 sample×layer 检查，不要求照搬母本的每层全局 barrier。

状态 payload 为 `28*T_i*2048*2` bytes。T=256 时每题28MiB，500题约13.67GiB，1000题约27.34GiB，另有前缀和文件开销；这是 CPU/磁盘缓存量，不是 GPU 峰值承诺。

## ReasonAQA5000 angular

每题仅一次正式 clean 前向，在最后一个有效输入位置采集 `h0…h28` 共29个2048维向量。h0 为 L1 实际输入，h28 为 L28 raw 输出，并与最终 RMSNorm 实际输入核对；不直接使用已归一化的最后 hidden_state。

逐题以 CPU FP64 计算 `acos(clip(cosine,-1,1))/pi`，再等题权平均。输出29×29距离矩阵、28点相邻更新曲线、span1…14、L2范数和相对更新。保留原三来源分组，候选正确/错误只作次要分组。

沿用 vendored kneed0.8.5，S=1、convex/decreasing、二次多项式、online。前向得到 encoder 末层e，反向用 A28…A(e+1) 的新坐标得到 decoder 长度d；映射 encoder=L1…e，core=L(e+1)…L(28-d)，decoder=L(29-d)…L28。保留原敏感性设置和2000次整题 bootstrap，每次重新检测双向边界。保留 None、端点、空core、失败频率和 shape_caution，不强迫产生循环区间。

合并 FP32 状态未压缩约1.106GiB，原始 BF16 逐题状态约0.553GiB。CPU analyze/plot 可脱离模型和音频重复计算，统计设置放入独立子目录。输出沿用八类 PNG/SVG 和原始数值。

## 实现与交付顺序

1. 新增共享 `eureka_analysis/`：原题池转换、分析题面/候选、GPU绑定、backbone捕获与重放、同长静音、状态存储和四进程协调。复用现有 `eureka_audio`，避免修改已交付推理/eval的计算与输出身份。
2. 新增 `eureka_tracing/` 三项任务，先完成共享模型/静音/28层patch及恢复，再接原统计和分组图。
3. 新增 `eureka_angular/`，复用同一 ReasonAQA5000 分析清单，完成29边界采集、28层统计、Kneedle/bootstrap与绘图。
4. 用真实小 Qwen3/Whisper、合成音频验证重放/静音/patch/原始边界；用真实四进程 CPU Gloo 验证分片、空分片、覆盖和中断恢复；检查真实 Bash 参数链、四卡资源及环境激活。真实完整权重与5090只在分配节点验证。
5. 交付 README、同步清单、CPU重算/恢复方式及四条真实提交命令。首次必要运行对照嵌在正式作业内，不增加独立 GPU 审计作业。

已交付入口（经GitHub同步到远程后执行）：

```text
code/RSmol/run_eureka_mmar_tracing_4gpu_5090.sh
code/RSmol/run_eureka_mmau_tracing_4gpu_5090.sh
code/RSmol/run_eureka_reasonaqa_tracing500_4gpu_5090.sh
code/RSmol/run_eureka_angular_reasonaqa5000_4gpu_5090.sh
```

计划独立 manifest/output 名称包含 `eureka_instruct`、任务、`native_bf16_sdpa`、`28layers`、`4gpu5090`、版本。不能用 Samsone 的 manifest、状态缓存或输出目录直接续跑 Eureka。是否运行成功以远程完整覆盖和结果为准，本方案不宣称生产显存、吞吐、筛选数量或曲线已验证。

来源：当前仓库两份 Samsone356M README、runtime/inputs/worker/results/metrics/knees/submit 及已有 eureka_audio 实现；固定版 [Eureka原生API](https://github.com/Alittleegg/Eureka-Audio/blob/51dac590e0c6e3c48d8094a5b5431c7f86ff3be4/eureka_infer/api/eureka.py) 和 [发布模型源码](https://huggingface.co/cslys1999/Eureka-Audio-Instruct/blob/219761da53c9c6c5900a84a723d88ccc29db66d3/modeling_eureka_audio.py)。
