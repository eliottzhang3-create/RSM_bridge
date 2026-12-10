# Loop/MMAR：56 逻辑层 k=9 注意力敲除

用户确认只做 MMAR、两条路径、k=9，仅原生题面加 ` answer: `；不提供 k=1、不重跑旧 Full。新增独立命名空间，复制旧 Full 两路径敲除中适用的数据、题面、恢复及统计流程，旧训练/Full/ADQA/Gate 实验不改。Windows 本地修改核心代码，经用户 GitHub 同步到 Linux；权重、数据、音频和 GPU 留在远程。

## 固定模型与数据

只加载这一 Loop checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt
```

复用原 schema2 完整 strict 恢复，从原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 初始化，恢复完整 LM/projector/学习后的共享 gate；核 recipe/schema/step12789/3epochs/cursor[3,0]、初始化 SHA、全部 state 键/shape/dtype/finite、冻结原值/checksum、embedding/head 绑定及加载后逐值相同。只恢复模型，不加载 optimizer/scheduler/RNG、不扫描训练库。

保持原 native32、hidden960、MLP2560、15 query / 5 KV GQA、RoPE 和34111头。FP32/eval/inference_mode/batch1/seed1234/noAMP/TF32off。正式 no-cache 前向直接使用原训练 RecurrentDecoder：与 strict loader 的 cache wrapper 共享全部只读 Parameter，单独复制 config，不复制完整 GPU 权重、不改物理 layer_idx。

MMAR 原 `data/MMAR/MMAR-meta.json`1000题，沿用旧 Full 的唯一合法 GT 规则，保留995题、排除5题。`reference_cohort.json`封存用户回传 Full/MMAR 的995 ID/原序/类别、5个排除ID和原source_index、metadata/scorer SHA；新运行必须一致。类别保留 Signal43 / Perception404 / Semantic411 / Cultural137。完整题目保留，不按 baseline 表现筛题，不补样、不纠正GT。

仅使用原问题和原序选项，经原生小写/ASCII规范化后追加精确 ` answer: `；没有额外字母回复指令或可选分支。完整 BPE offsets 定位选项，不拼接分段分词、不截断。原空槽保留编号但不入候选 softmax/选项区间，后面字母不移位。

## 逻辑坐标、五阶段与 gate

| 阶段 | 逻辑层（1-based） | 物理层 |
| --- | --- | --- |
| front | 1–13 | 1–13 |
| pass1 | 14–25 | 14–25 |
| pass2 | 26–37 | 14–25 |
| pass3 | 38–49 | 14–25 |
| tail | 50–56 | 26–32 |

G1/G2/G3在逻辑25/37/49之后融合，gate不计为attention层。每次完整前向核56次attention/56block、3次原gate、1次final norm。以实际attention调用序号选择掩码；例如物理14的逻辑14/26/38可分别命中，不会按物理模块把三遍一起敲掉。各遍使用相同原token位置/RoPE，不能给循环遍加位置偏移。

## 条件：112个k9窗口＋14个整遍组合＋baseline

每条路径中心逻辑层1～56，窗口 `[max(1,L−4), min(56,L+4)]`，只在整网两端裁剪，不在阶段或gate边界裁剪。例如：

- L1：1～5；L56：52～56。
- L25：21～29＝pass1物理21～25＋pass2物理14～17，跨G1。
- L37：33～41＝pass2物理21～25＋pass3物理14～17，跨G2。
- L49：45～53＝pass3物理21～25＋tail物理26～29，跨G3。
- front/pass1边界在13/14之间，属于阶段跨界，不是gate。

每条件保存完整 `layers/coordinates/segments`、实际宽度、跨越的stage/gate边界及 `crosses_cycle_boundary`。后者专指pass1→2或pass2→3；pass3→tail另明确列在stage/gate跨界字段。整遍组合可不连续，例如pass1+3不含pass2，必须以layers/segments为准，不能把start/end外包络误当成连续范围。

| 路径 | Query | Key |
| --- | --- | --- |
| audio_to_options | 全部非空原槽标签/分隔符/正文 | 音频位置1～50，不含SEP0/51 |
| options_to_answer | 最后有效prompt位置，预测首答案token | 上述全部选项位置 |

不先输入GT字母；若先输入首答案字母再观察其hidden，就会错位到下一token。两路径的所有15头在softmax前加负无穷，其他连接正常重新归一化；不置零V/audio embedding、不删除整个attention、不改参数。baseline与KO同为显式4D additive causal SDPA，无cache。GT只参与评分，不影响掩码。

另按此前确认计划，每条路径增加整遍1、2、3、1+2、1+3、2+3、1+2+3，共7条件，分别屏蔽对应12/24/36次核心attention中的该路径。此14条件独立标记 `kind=pass_set`，不混入k9曲线。三个gate在所有条件下自然重算，不冻结baseline gate、不强制开关gate、不跳过循环。

每题baseline1＋两路径×(56窗口＋7组合)＝**127条件**，995题**126365次完整正式decoder前向**；首题诊断另计。每题仅一次本模型公开音频前端编码，clean prefix复用；所有条件从原始输入独立前向，不累积前一干预状态或KV。

## 指标与解释

当前准确率仍为**下一token的选项字母评分**：取 a/b/c/d 等有效原槽字母的最终logit最大者，并与GT槽比较。概率、NLL也仅基于这些字母token；没有计算完整选项文本的序列log likelihood，也没有自由生成后解析答案。删除额外指令只改变输入题面，不自动改变评分对象。


主指标 `100×(accuracy_KO−accuracy_baseline)`，次指标 `100×mean(p_KO(gold)−p_baseline(gold))`，负值表示敲除削弱表现。保留正确→错误/错误→正确、每槽logits/probabilities、完整词表label mass和gold概率、稳定gold NLL、选项归一化熵。`gold_margin`明确为正确logit−最高错误logit；旧Full字段margin是top1−top2，本包另存 `top_two_gap`，不能混用。

10000次seed1234逐题paired bootstrap，准确率和概率都有点态95%CI；重复canonical音频路径时另补cluster版本。全995为主，MMAR类别及baseline正确/错误只作描述分组。整遍联合效果实测，不把单层/窗口效应相加当作联合因果效果。56×2窗口扫描是探索性定位，点态CI不是全曲线同时置信带，不能只凭孤立峰值宣称唯一关键层。

原生2D参考、重复/null/末层/恢复前后数值只记录，不新增atol/rtol硬门槛；正式shape/finite/轨迹/参数/身份/覆盖错误仍失败。任一诊断的full或label top1改变会标 `scientific_status=REVIEW_REQUIRED`，采集继续，不冒称科学数值PASS。

单次末层逻辑56 Audio→Options是诊断控制：同层新选项状态来不及再被readout读取，数学上应不影响输出；它不是k1扫描，不额外生成k1结果。k9中心56会覆盖52～56，不要求为零。Options→Answer末层可直接影响readout。

两条路径分别敲除只能说明当前系统对这些连接的依赖，不能单独证明同一份音频证据沿完整两跳链路传递。选项→答案也包含候选文字/标签的影响；后续遍的音频位置是已经变换的表示。

## 同步、提交与资源

本包没有自动stage/commit/push或提交GPU。`sync_files.txt`列出完整依赖库存；新增实验自己的文件可以按下面命令审阅后提交：

```powershell
git add -- code/RSmol/samsone356m_loop_mmar_attention_knockout code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh tests/test_samsone356m_loop_mmar_knockout.py tests/test_samsone356m_loop_mmar_knockout_pipeline.py tests/samsone356m_loop_mmar_knockout_fixture.py tests/validate_samsone356m_loop_mmar_knockout.py tests/check_samsone356m_loop_mmar_knockout_delivery.py audit_reports/samsone356m_loop_mmar_knockout_protected.json audit_reports/samsone356m_loop_mmar_knockout_validation.json audit_reports/samsone356m_loop_mmar_knockout_real_inputs.json audit_reports/samsone356m_loop_mmar_knockout_delivery.json audit_reports/samsone356m_loop_mmar_knockout_native_revision_before.json RM.md
git diff --cached --stat
git commit -m "Add isolated Loop MMAR logical k9 attention knockout"
git push
```

远程RSLAM根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar
```

**仅一个pdgpu-3090 / 1GPU / 8CPU / 32G / 1node作业**，含两路径和全部127条件；不是旧八卡任务、不使用torchrun/DDP。镜像`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，环境`mellow_c8204d8`保持。CPU环境/metadata/scorer/全部题面/完整strict模型准入通过后才vc；GPUworker在Torch导入前绑定唯一scheduler可见卡，再重核绑定。登录节点不会运行CUDA推理。

可选预览或CPU准入（均不提交GPU）：

```bash
bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar --check-args
bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar --preflight-only
```

默认输出`outputs/RSmol/samsone356m_loop_mmar_attention_knockout_fp32_k9_step12789_native_v2/loop/mmar/`；独立冻结输入在`data/同命名空间/mmar/manifest.json`。`--output-root`可指定新根；输入/源码真变化须用新根及新manifest，不能混写旧owner。同参数重提补缺，完整后不新增worker前向。不要同时提交两个写同目录的任务。

提交日志在`code/RSmol/log/samsone356m_loop_mmar_attention_knockout/`，节点详见输出`worker.log`和`ranks/rank00/worker_report.json`。journal每条件checksum/fsync；半行先备份再恢复，完整坏行/错顺序/错mask调用身份拒绝。完整文件含input_manifest/run_config/model_audit/controls/samples/progress/raw_complete/experiment_report。CPU/GPU完整JSON配置往返避免整数键误拒绝，source使用LF规范化，旧来源不修改。

继续不做全库音频内容hash或预解码。只在实际题推理时SoundFile FP32→各声道16k→mono→首30秒/补480000→Whisper50/两SEP。metadata/scorer/模型/源码/清单/记录身份仍检查。

## 图表和CPU重算

完成后自动生成`analysis_b10000_seed1234/`：

- `mmar_loop_audio_to_options_k9`、`mmar_loop_options_to_answer_k9`，各PNG+SVG。每张上部准确率差值、中部正确项概率差值、下部56×56精确窗口覆盖图；五阶段色带、G1/G2/G3红虚线、跨阶段窗口空心点，末端裁剪可见。
- `mmar_loop_core_centers_k9`：三个循环遍按中心物理L14～25对齐。空心点明确窗口跨阶段，不能解释为只敲该遍。
- `mmar_loop_pass_combinations`：七种整遍组合，单独展示准确率和概率差值。
- `window_metrics.csv`、逐层映射`window_ranges.csv`、`paired_probabilities.jsonl`、`paired_deltas.npz`、`row_map.json`、`summary.json`、`analysis_report.json`。

只重算CPU统计/图，无需GPU、权重或音频：

```bash
bash code/RSmol/samsone356m_loop_mmar_attention_knockout/run.sh analyze mmar
```

只有采用相同原生题面的Full k9结果才能比较。此前带额外字母回复指令的Full结果会被明确拒绝，不能与本轮混画为同题面效果。若已有匹配的原生Full完整`analysis_b10000_seed1234`，可单独只读比较：

```bash
bash code/RSmol/samsone356m_loop_mmar_attention_knockout/run.sh compare mmar --full-analysis-dir /absolute/path/to/native_Full/analysis_b10000_seed1234
```

也可在提交时传该参数自动比较；不传时完全不依赖Full输出。本轮没有改动或自动重跑此前Full实验。比较核Full/MMAR/k9/FP32/题面/metadata/scorer、995题ID/顺序/类别/audio、完整995×65旧raw和概率一致性。输出Loop56和Full32**分开横轴**、同路径统一纵轴，不把逻辑30当物理30；另报告两模型baseline四类分组和Loop各条件的组内效应。Full来源只读不改写、不重签；analysis-only旧导出没有权重字节/完整token IDs，因此不会声称重新完成了这些资产的独立验收。

最终检查：`experiment_report.status=PASS`、rows995、conditions127、worker正式记录126365，且analysis报告的scientific_status可解释。PASS仅表示采集/分析流程完成；REVIEW_REQUIRED必须查看诊断。图不可用时明确`PASS_NUMERIC_PLOTS_UNAVAILABLE`，可用现有Matplotlib环境CPU补画，不安装依赖。

## 本地验证范围

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_loop_mmar_knockout.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
```

实际结果及失败历史见`audit_reports/samsone356m_loop_mmar_knockout_{validation,real_inputs,delivery}.json`。验证包含真实小native32/56完整BPE/34111头与学习gate的独立QKV/RoPE/softmax/FFN/融合公式、三遍单独命中/边界窗口/整遍组合/异常清理、schema2实际序列化strict恢复、真实WAV公开prefix、生产960维15:5GQA、真实MMAR995 metadata/分词、旧指令Full对照拒绝及匹配原生Full夹具核验、完整合成995×127采集与13条件中断/partial恢复/完成零新增前向、单卡绑定/实际Bash与mock vc。

本地MMAR音频仍为tar，只审metadata/tokenizer，未完成远程音频存在/解码审计。生产checkpoint、CUDA、3090吞吐和真实准确率未在本地运行；完整cohort概率与GPU/vc准入是明确夹具。只使用已有依赖，音频ABI适配仅测试进程，不修改生产环境。
