# Samsone356M Stage2：MMAR 五槽与第二轮贡献实验

## MeSH 数值诊断修复与登录节点直接运行（当前用法）

用户确认Baseline已经PASS/1000题；MeSH旧运行在首题的第二轮增量恒等式FP32断言退出。
旧检查对两个FP32读取状态的差分使用固定2e-5门槛，可能被消减/舍入残差触发。
现已取消所有浮点容差硬门槛：来源重构、增量恒等式、native logits和lambda端点均只记录差异；
额外用捕获来源做FP64代数重构，不改变模型FP32前向或已有实验定义。
形状、finite、层/router/FinalNorm轨迹、checkpoint身份、绑定权重、完整覆盖和模型状态不变仍检查。
如果native参考argmax不同，记录`numerical_review_required=true`供本地复核，运行完成PASS只表示完整执行。
FP32恒等式残差不等于模型logits误差。

按用户要求，MeSH新增`direct`，不调用vc、torchrun或调度器，直接在当前登录节点进程执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/samsone356m_mesh_mmar_analysis/run.sh direct --check-args
bash code/RSmol/samsone356m_mesh_mmar_analysis/run.sh direct
```

默认明确使用CPU、一个计算线程；完整1000题/23种MeSH条件不变，CPU耗时尚无生产实测。
如当前节点实际有一张CUDA卡，可显式选择（不自动申请卡）：

```bash
bash code/RSmol/samsone356m_mesh_mmar_analysis/run.sh direct --device cuda:0
```

CPU模式不要求CUDA、也不查询CUDA峰值；显式CUDA模式要求实际可见一张卡，使用逻辑cuda:0。
不会因设备不可用、OOM或数值差异自动更换设备/精度/题集。
两种设备是替代用法，不要同时运行；中断后使用原设备和相同参数重提direct恢复。

默认输出根不变，但修复后MeSH写入`mesh_v2/`，保留旧失败`mesh/`和已完成`baseline/`所有原始文件。
不要重跑all或baseline。完成后原CPU打包命令直接可用：

```bash
bash code/RSmol/samsone356m_mesh_mmar_analysis/run.sh pack
```

打包优先读取`mesh_v2/`，Baseline保持只读。`legacy_source_v1.json`记录旧源码身份
`44a36e633ddf2ae5b77f9260e55bbfc50f35062d5a55d4d4d4e32b02abec570a`；
只允许本次诊断/入口修订，236份依赖、数据前端、tokenizer、指标及七个Baseline数学前向方法均须保持。
未知旧版本或科学计算变更不能借此复用；不会伪造或重写Baseline的source SHA。
回传包仍规范为`mesh/`与`baseline/`，包含新旧源码兼容证据和两模型执行环境（CPU/GPU差异如实记录）。
当前工作区的`analyze_results.py`已支持该只读兼容复用，旧Baseline无需GPU/CPU重推。

修复后完整本地CPU回归21/21通过、0skip，包含高尺度FP32消减、native数值不一致仅记录、
CPU默认/显式CUDA零调度入口，以及旧Baseline文件不变的打包解压和本地分析回归。
这些是小模型/夹具验证，未代跑登录节点生产MeSH，也未读取远程Baseline结果。

以下保留原实验配置和可选单3090提交入口说明；本次重跑按本节direct命令执行。

Windows 本地维护代码，经用户 GitHub 同步；生产权重、MMAR 音频和 CUDA 位于远程 Linux。
本包只采集推理结果和内部张量，不在远程生成科学统计/图表。统计、配对 bootstrap、分组、案例和绘图由
`C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis\analyze_results.py` 在当前工作区完成。

## 固定对象与24个条件

默认权重不搜索 latest，完整恢复目标模型，保留已学习的 projector、32层LM、FinalNorm、绑定 head 和六 router：

| model | schema/stage | 相对 outputs/RSmol 路径 |
|---|---|---|
| mesh | 454/MESH_STAGE2 | `samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261218_235533710792184/formal/checkpoints/model--step-4264.ckpt` |
| baseline | 455/NONLOOP_STAGE2 | `samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1/formal_20261219_185111308657375/formal/checkpoints/model--step-4264.ckpt` |

严格复用 `samsone356m_stage2_compare_eval.runtime.construct`，检查来源、最终4264、两轮终点、recipe、具名参数库存、
FP32/finite、冻结参照及权重绑定。发布356M只作构造/冻结参照，不重新读取Stage1文件，不安装optimizer、scheduler、RNG或游标。
新包包含236份既有源码/资产的归一化LF SHA保护；训练和旧评测文件没有修改。

| 条件 | 数量 | 定义 |
|---|---:|---|
| Baseline | 1 | 原生32层 |
| MeSH Full | 1 | 13＋15×2＋4，47次执行 |
| MeSH Early | 1 | `read_final(M1, query=normal_H1)` 后完整coda；无第二次Core或write1依赖 |
| 第二轮写入强度 | 3 | `M1+lambda*(M2-M1)`，lambda=.25/.5/.75；0/1由Early/Full提供 |
| 阶段×槽位读取干预 | 15 | 三个read阶段各屏蔽一个槽，以剩余四个原logits稳定softmax归一化；真实重算后续网络 |
| 静态化 | 3 | 仅write、仅read、全部write/read替换为对应阶段/区域的交叉拟合均值 |

每个 coda 都处理完整序列 L29–32，原FinalNorm/head一次，最后只读取最后前缀位置的第一个答案token logits。
不做memory×query矩阵、自由生成、官方评分、逐层logit lens、探针训练或注意力头实验。

实现和CSV的阶段编号0/1/2分别表示Prelude后、Loop0后、Loop1后（对应论文记号-1/0/1）：
`write_pre/read_pre`、`write_0/read_0`、`write_1/read_final`。
trajectory中的block_calls记录实际执行的本分支调用；Early共享第一轮状态，所以该字段只列后4层，
`effective_model_blocks=32`记录其完整依赖路径，不能把分支调用数当作独立完整模型的计算量。

## 输入、指标和区域

完整MMAR metadata1000原序，原选项槽序（含空槽），不裁题/删题/重排。保持原生SoundFile FP32→逐声道16k→mono→
首30秒/右补480000→Whisper50/两SEP；native lowercase/ASCII、34111词表和精确` answer: `。
FP32/batch1/seed1234/eval/inference_mode、noAMP/noTF32/noKV，context8192，不截断。
两模型各自编码、投影；同模型全部条件共享本题原生前缀。

候选是裸小写a…原最后槽字母，要求不同且保留的普通单token。GT仅用于事后度量，不进入prompt/前向。
记录原始候选logits、完整词表logsumexp/熵/Top10、候选概率、完整词表字母概率、字母总质量、NLL-choice、NLL-vocab、
候选熵及归一化熵、正确项排名/margin、top1-top2 margin、Brier、并列和空槽质量。
校验 `NLL-vocab - NLL-choice = -log(letter_mass)`。
GT按唯一strip/lower正文匹配，未映射/歧义在全1000严格accuracy计错，GT指标为null并单列有效分母。
本地已核MMAR995唯一、5未映射，4题空槽；远程仍核实际metadata身份。候选字母诊断不等同官方生成准确率。

BPE offset精确标注audio、question、option_label、option_body、answer_cue、readout、SEP、separator、mixed。
`base_regions`保留readout属于cue的关系；静态化和互斥区域汇总将readout单独处理。没有答案字母输入。

自然前向采集六router的全token五维概率、三阶段四来源精确系数、贡献范数/有符号投影/余弦、
五槽范数/槽间余弦、readout的五槽/query/来源向量，以及第二轮write/read重合和有效增量范数。
逐题核精确来源重构及`Full_coda_input-Early_coda_input = overlap * Core1_output`。
这些是coda前的精确关系，不是非线性输出logit贡献百分比；slot0始终有embedding加性来源，不是覆盖式存储。

## 两遍、单卡与静态化

`all`只提交**一个**`pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`作业，在同一张卡上先mesh后baseline。
两个完整CPU模型分别在独立进程中准入并退出，才调用一次vc。一个模型CPU失败可提交另一已通过模型，但总体返回非零，
报告精确列出失败项。两者均失败零提交。worker模型间释放引用和CUDA缓存。
保留容器GPU隔离，不将NVIDIA宿主UUID/编号当CUDA ordinal；以Torch实际可见一张卡为准，使用逻辑cuda:0。

MeSH第一遍每题只调用一次原生音频encoder/projector，运行20个非静态条件并落盘。
全题自然路由完成后按完整audio相对路径分组、SHA排序轮转分五折；每题均值仅来自其他四折，禁止同录音泄漏。
同阶段/区域采用题内token平均后跨题平均，不让长题主导；readout有独立profile。
罕见区域没有其他折donor时明确记录fallback为其他折全区域、题等权均值。均值不使用GT或正确性。
第二遍从校验过的FP32前缀缓存运行3种静态化；不重复解码音频、不跨模型共用projector输出。
缓存是远程输出目录中的`prefix_cache/`，按真实长度占用磁盘，保留供中断恢复，回传包不包含它。

## 同步和提交

本地仓库根审阅新增清单后自行同步；本任务不自动Git暂存/提交/推送：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_mmar_analysis/sync_files.txt
git diff --cached --stat
git commit -m "Add Stage2 MeSH MMAR slot and second-loop interventions"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_mmar_analysis_3090.sh all --check-args
bash code/RSmol/run_samsone356m_mesh_mmar_analysis_3090.sh all
```

`--check-args`只用标准库、不读资产、不写输出、不调用vc；CPU-only可用同入口`all --preflight-only`。
无需单独smoke作业。实际作业内的首三题、最后一题和每次续跑首个新题核自然Full与原生完整词表logits/argmax，
差异和argmax一致性仅记录，不设浮点容差门槛。每个条件核真实层调用、router轨迹、完整coda、一次FinalNorm；结构失败停止本模型，保留已完成记录。
生产3090显存/速度未在本地实测；不会自动降精度、截断或缩小题集。

默认输出根：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_mmar_analysis_step4264_fp32_v1`。
日志和sealed CPU配置：`code/RSmol/log/samsone356m_mesh_mmar_analysis/`。
`SUBMITTED`仅表示一次作业提交成功；两个`analysis_report.json`均PASS且1000题完成才可打包。

中断后重提相同入口和参数即可；也可只重提失败模型（替代用法，不与all重复提交）：

```bash
bash code/RSmol/run_samsone356m_mesh_mmar_analysis_3090.sh mesh
bash code/RSmol/run_samsone356m_mesh_mmar_analysis_3090.sh baseline
```

支持`--output-root`、metadata/audio根、发布参照/文本资产覆盖；目标checkpoint覆盖只允许单model。
完整相对音频路径、内容/前缀SHA、catalog/prompt/source/assets/checkpoint绑定拒混写，不按basename或跨节点inode比较。
运行中的checkout不能git pull。参数及全部buffer前后完整摘要必须不变。

## 打包回传

两个模型完成后，在登录节点CPU执行完整性检查和打包，不加载模型或CUDA：

```bash
bash code/RSmol/samsone356m_mesh_mmar_analysis/run.sh pack
```

输出根下生成`samsone356m_mesh_mmar_results.tar.gz`，回传该文件到当前分析工作区。
包中有每模型run_config/input_catalog/prompts/model_audit/analysis_report/questions/progress，
MeSH calibration和逐题traces，以及逐文件SHA transfer_manifest；不含权重、音频或前缀缓存。
只回传CSV不足以重新开展逐题研究。

## 验证范围

本地验证使用既有离线Torch/Transformers和测试启动器的TorchAudio扩展隔离；生产音频后端不修改，不安装依赖。
包含真实小native32/MeSH47 eager/SDPA多prefix、原生对齐、Early无第二轮依赖、lambda端点、
15种完整后续重算、静态profile等价、完整序列coda、源分解、近one-hot读取屏蔽、状态不变/hook清理、
原Stage2实际producer载荷严格恢复、完整MMAR BPE及WAV前缀、交叉拟合、两阶段中断续跑、完成复用、打包、本地统计与图表、Bash/单卡模拟提交。
验证报告保留失败历史和最终结果。所有生产checkpoint、全库真实音频、CUDA显存吞吐和真实准确率均需远程实际执行。

本地正式安装路径验证：16/16通过、0skip，源码身份与暂存版本一致；12类本地PNG/SVG图表使用明确CPU夹具验证。
在既有本地环境运行 `tests/validate_samsone356m_mesh_mmar_analysis.py` 可复验；它调用当前工作区验证器，
`--workspace`可显式指定分析工作区。该验证器不作为远程GPU作业的额外前置步骤。
