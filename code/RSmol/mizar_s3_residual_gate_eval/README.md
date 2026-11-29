# S3 residual gate 三模型：统一评测与 MMAR20 门控诊断

## 本次任务：step2132 六项评测、step4264 三项诊断

同下表三个 run，显式选择 `--step 2132` 即分别评测第一轮结束的 checkpoint；省略该参数仍选择4264。
也可单模型显式传入 `--checkpoint .../model--step-2132.ckpt`，自动识别步数；若同时指定 `--step` 必须一致。
2132要求游标`(1,0)`，4264要求`(2,0)`，训练配置仍为两个epochs／总4264。无训练源码SHA门槛。

远程仓库同步后，以下两条分别提交 **6项完整评测** 与 **3项门控诊断**，共9个独立4090任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh all --step 2132
bash code/RSmol/run_mizar_s3_residual_gate_diagnostics_4090.sh all
```

完整评测各模型分别跑MMAU1000／MMAR1000，音频中间20秒、FP32、prompt256、greedy300、无KV及官方评分全部沿用下文设置。
新完整评测输出至 `<run>/eval/mizar_s3_residual_gate_eval_20261129_v2/{mmau,mmar}/model--step-2132/`。
本版改动代码后使用v2，旧v1结果留在原处；不尝试将旧代码生成的raw混写进新结果。新代码再评4264也使用v2。

仅打印绑定／命令、或仅CPU预检可分别加 `--check-args`、`--preflight-only`，不会提交GPU。
单模型示例（与all择一，避免重复提交）：

```bash
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l11_14x3 --step 2132
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l17_20x3 --step 2132
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l21_25x3 --step 2132
bash code/RSmol/run_mizar_s3_residual_gate_diagnostics_4090.sh l11_14x3
bash code/RSmol/run_mizar_s3_residual_gate_diagnostics_4090.sh l17_20x3
bash code/RSmol/run_mizar_s3_residual_gate_diagnostics_4090.sh l21_25x3
```

诊断入口固定为MMAR、step4264，不接受2132；使用原始metadata顺序前20条，不排序／筛选，三模型题目相同。
正常生成答案，不把标准答案输入模型；保存原音频路径、题目、选项、标准答案、生成raw和token IDs。
每题音频只编码一次，仍使用公共原greedy解码函数；生成完额外做一次“原prefix＋生成的非EOS答案”完整因果前向。
每个位置只统计一次，含生成的最后一个非EOS token（即使在300上限时尚未回输入）。EOS不计入答案统计，额外前向不参与生成。
hook仅读取两个gate的真实sigmoid输出，同时比较生成期间相同位置门控的因果一致性（atol/rtol均1e-4）。数值差异写入报告，结果仍保留。

第1遍为普通F(H)，无门控／循环偏置；仅第2、3遍分别报告统计。区域如下：

- `audio`：位置0..125，共126个音频token。
- `question_text`：位置127..382内实际有效的题目＋选项，排除PAD及特殊token。
- `answer`：位置383起的模型生成非EOS token；首token就是EOS时数量0、统计null。
- `separator`、`prompt_special`、`prompt_padding`分别单列，仍保持推理时PAD可见。

每题／每轮／每区域记录count、mean、median、min、max。偶数长度中位数取中间两值平均。
汇总同时提供所有token合并统计和各题均值的统计（等题权均值），避免混淆token权重与题目权重。
门控为残差更新系数0..1；数值大表示该token的该轮更新系数大。
两个静态576维loop_bias分别记录完整向量、有符号mean／median／min／max、mean_abs／max_abs／L2／RMS；不按题目重复累计。

各模型诊断结果：

```text
<run>/eval/mizar_s3_residual_gate_mmar20_20261129_v1/mmar/model--step-4264/
  samples.jsonl              # 逐题原记录、音频路径、生成回答、位置划分和全部token gate
  per_sample_gates.csv       # 逐题×两轮×三个主要区域
  gate_summary.json         # 合并token、等题权汇总及统计定义
  gate_summary.csv
  loop_bias.json            # 两轮统计和完整576维向量
  loop_bias.csv
  diagnostic_report.json    # 完成数、模型审计、因果一致性；不执行20题官方评分
```

相同命令可续跑，已完成行不重复推理；完整坏行／身份冲突拒绝混写，未完成末行可恢复。
诊断日志与提交报告位于 `code/RSmol/log/mizar_s3_residual_gate_diagnostics/`。
资源与完整评测相同：pdgpu-4090／1GPU／8CPU／32G／1node、原镜像和conda。

## 原有step4264统一评测说明

三个用户指定的 **step4264** checkpoint 各做 MMAU test-mini完整1000题和MMAR完整1000题，共六项。
独立包 `mizar_s3_residual_gate_eval/` 和入口 `run_mizar_s3_residual_gate_eval_4090.sh`，原训练／此前评测不改。
本地Windows修改代码，经GitHub中转，生产权重、数据、结果在远程Linux。不自动commit/push或提交GPU。

## 三个精确绑定

下表三条路径的共同前缀为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/`，共同后缀为 `/formal/checkpoints/model--step-4264.ckpt`。
完整绝对路径保存在 `targets.json`，无需手写checkpoint参数，不扫描latest。

| 提交别名 | 输出目录／run | 实际执行（原始层号） | block数 |
| --- | --- | --- | ---: |
| `l11_14x3` | `mizar_s3_l11_14x3_residual_gate_2epochs_gbs128_5090/formal_20261129_000311502360580` | L1..10 → (L11..14)×3 → L15..30 | 38 |
| `l17_20x3` | `mizar_s3_l17_20x3_residual_gate_2epochs_gbs128_5090/formal_20261129_004314236065729` | L1..16 → (L17..20)×3 → L21..30 | 38 |
| `l21_25x3` | `mizar_s3_l21_25x3_residual_gate_2epochs_gbs128_5090/formal_20261129_004333523961568` | L1..20 → (L21..25)×3 → L26..30 | 40 |

三者均保留30个物理层和459项状态。循环后的L15、L21、L26分别可训练且仅执行一次。
第一遍普通F(H)；第二、三遍分别有独立gate和次数偏置：

```text
X = Hprev + repeat_bias[r]
Hnext = X + sigmoid(Linear_r(RMSNorm(X))) * (F(X) - X)
```

两个gate为独立 `Linear(576,1)`，RMSNorm无affine、使用原LM epsilon，两个bias为 `[2,576]`。偏置进入gate／F／残差直通，作用于全部audio／SEP／prompt／PAD／生成token。没有音频锚点重注入。
正式评测调用各自原训练模型，不另写近似结构；每次完整forward重建状态，审计38／38／40轨迹、三遍入口、两个gate各一次、两次门控更新和final norm一次。

## 保持此前统一评测设置

**长音频取中间连续20秒，短音频右侧补零到20秒。** 沿用此前公共评测的SoundFile→mono→resample32k→center20顺序；10＋10在CED前拼回完整20秒，每题只编码音频一次。
原S3训练预处理为resample→mono→center20／prompt无EOS／answer96。此次通过独立 `eval_audio.py`、`audio_io.py`、`eval_text.py` 使用公共评测设置，不调用训练tokenize。

- MMAU test-mini／MMAR各完整1000，原固定选项顺序和小写题面，原空格 ` <|endoftext|>` 后缀；不新增仅字母指令或候选likelihood。
- prompt256右截断和右补PAD `!`=17，SEP／EOS=0，audio126＋SEP1＋prompt256＝383，首答案logit382。
- FP32、eval、batch1、seed1234、无autocast、TF32 off；原因果attention、PAD可见、attention_mask=None。
- 无KV，每token完整重算、argmax、最多生成300，首EOS停止；raw decode不改写，直接交原官方scorer。
- 统一 **pdgpu-4090／1GPU／8CPU／32G／1node**，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、conda `mellow_c8204d8`、Transformers4.54.1，无额外GPU smoke。

原音频／prompt／生成／官方评分数值函数与此前S3 full eval逐函数AST对照；逐题记录实际prompt token／mask和两段音频SHA，便于核对可比性。此次不重跑baseline。

## 合同、源码及权重恢复

自动使用同run `formal/runtime.json`。CPU核验schema/formal/route、checkpoint与runtime的合同内容、模型层轨迹／gate／bias／训练层／输入布局、8×4×4、每轮2132／总4264，以及所选步数的游标（2132为`(1,0)`，4264为`(2,0)`），拒绝其它架构或旧S3半轮模型。
**按用户要求，训练源码SHA、合同SHA、冻结摘要和官方资产文件SHA均不作为评测门槛。** 原记录值仅供报告追溯，不要求与本地值匹配，也不要求用户提供SHA。
只恢复模型，允许已完成checkpoint评测，不创建／恢复optimizer、scheduler或训练RNG，也不重新prepare训练manifest。

模型直接从仓库中对应的 `mizar_s3_l11_14x3_residual_gate`／`mizar_s3_l17_20x3_residual_gate`／`mizar_s3_l21_25x3_residual_gate` 加载；检查实际import路径，不再制作或读取训练源码快照，不调用Git历史。
`source_manifest.json`保留上版历史记录，当前评测不读取它作为准入条件。旧source cache无需删除。评测代码／输入指纹继续用于续评身份，防止不同结果混写，不与checkpoint训练SHA比较。

GPU检查原Mizar构造资产存在且非空，以原loader继承454状态并注册一次适配参数，再strict覆盖459项checkpoint。
覆盖后不再enable_training／enable_adapters，保留训练后的循环层、后接可训练层、两个独立gate与两个bias；检查names／shape／dtype／finite／tied及恢复后逐tensor等值。
冻结CED、projector、embedding／tied head、其它层和final norm依各自parameter_role与初始化逐tensor相等；不比较保存的摘要，训练role不强制回官方值。
随后全模型eval／frozen，FP32数值保持。

## Git同步与六条提交命令

`sync_files.txt`列此次交付；`reference_dependencies.txt`列需随仓库保有的已有共享依赖和训练源码。
本地PowerShell仓库根，审阅后自行提交（助手未自动执行）：

```powershell
Get-Content code/RSmol/mizar_s3_residual_gate_eval/sync_files.txt | ForEach-Object { git add -- $_ }
git diff --cached --check
git diff --cached --stat
git commit -m "Add epoch checkpoint evaluation and MMAR gate diagnostics"
git push
```

远程Linux仓库根，同步后可先只打印六项绑定和资源：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh all --check-args
```

分别提交六项：

```bash
# L11–14×3
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l11_14x3 mmau
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l11_14x3 mmar

# L17–20×3
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l17_20x3 mmau
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l17_20x3 mmar

# L21–25×3
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l21_25x3 mmau
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh l21_25x3 mmar
```

或者一次提交全部六项，与上述六条 **择一** 避免重复提交：

```bash
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh all
```

每模型两项可省略benchmark，例如 `... l11_14x3`。批量只CPU预检：

```bash
bash code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh all --preflight-only
```

一次调用每模型CPU admission仅一次，失败该模型两项均不vc，其他模型继续；单vc失败继续后项并整体非零。
READY_FOR_GPU只表示CPU header/runtime/架构通过；GPU检查完整资产／tensor／CUDA，SUBMITTED只代表调度提交成功。
保留原 `RSMOL_CONDA_BASE`／`MELLOW_CONDA_BASE` 覆盖。单模型可显式覆盖 `--checkpoint`／`--runtime-config`／`--output-root`，只接受step2132／4264及本路线；all不允许单checkpoint/runtime覆盖，非标准目录需同时明确runtime和output。

## 输出与续评

每模型在各自run下输出：

```text
<run>/eval/mizar_s3_residual_gate_eval_20261129_v2/
  mmau/model--step-4264/
  mmar/model--step-4264/
```

模型／任务／checkpoint隔离。`run_config.json`固定checkpoint/runtime/源码/数据/scorer/协议；`raw_generations.jsonl`逐题保存raw及实际输入指纹，另有progress、model_audit、evaluation_report和原官方预测／评分日志。
相同单项命令重跑只补剩余题；坏完整行、冲突progress、错身份、缺题／重复拒绝，仅恢复未写完末行。完整1000且无skipped后评分，官方scorer成功／完整分母及evaluation_report PASS才完成。
延续此前MMAU/MMAR行为，续评／重评分仍加载模型核验。
日志 `code/RSmol/log/mizar_s3_residual_gate_eval/s3rg-<model>-<task>-<tag>.JOB.log`；同目录timestamp `.submission.json`记录每模型预检、每项确切路径与vc返回。

## 本地验证边界

本次最终28/28 CPU测试通过，无skip。新增覆盖2132真实torch.save/load与游标、六项／三项提交绑定、三模型eager／SDPA只读hook生成一致、诊断与完整评测实际输入指纹及一次音频编码、空答案／300上限683位置、统计与偏置计算、前20原始顺序／中断补13条及CSV/JSON交付。生产checkpoint／CUDA未在本地运行。

入口 `tests/validate_mizar_s3_residual_gate_eval.py`，报告 `audit_reports/mizar_s3_residual_gate_eval_validation.json`。
真实小30层Llama eager／SDPA对三模型验证非零且彼此不同的gate／bias独立残差公式、38／38／40轨迹、后接层单次、final norm一次、无跨forward状态；实际479／383／384前两答案logits／argmax与未来因果性。
严格加载保留全部训练role，错误state／冻结漂移拒绝；实际loader覆盖零初始化适配器的控制流用明确官方资产／CUDA CPU夹具。
真实本地release tokenizer验证统一EOS／PAD／截断；真实24s双声道16k音频验证中心20秒、短右补零、六任务同实际输入指纹和每题一次编码。
六项完整1000题runner、13题中断后补987、raw原样预测／完整分母／坏行拒绝用明确模型／音频／parquet夹具；新增回归覆盖三个模型训练SHA与本地不同或完全缺失仍可CPU准入、无需Git历史、错误架构仍拒绝，Bash／quoted args真实执行，vc仅模拟。
本地不读取远程三个生产checkpoint／音频，不把CPU测试当CUDA／4090显存速度或正式分数通过。
