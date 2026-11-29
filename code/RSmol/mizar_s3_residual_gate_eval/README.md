# S3 residual gate 三模型：MMAU／MMAR 六项统一评测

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

自动使用同run `formal/runtime.json`。CPU核验各自schema/formal/route、完整合同SHA、训练代码SHA、S3八来源与选择seal：272796行、两完整epochs、8×4×4、每轮2132／总4264、最终游标`(2,0)`。
使用各自原 `semantic_contract` 重建预期语义，严格核验模型／gate／bias／训练层／分组LR等配方，拒绝其它路线或旧S3半轮合同。
只恢复模型，允许已完成checkpoint评测，不创建／恢复optimizer、scheduler或训练RNG，也不重新prepare训练manifest。

`source_manifest.json` 固定Git `c5c81ed945547bf564c510939feb2a6f58d672c2`，保留各路线完整 `code_digest` 依赖：训练Python／Shell／release manifest、外层入口和S3数据prepare；L11–14额外包含原L9转发入口。
三个快照分别39／38／38文件，保留repo目录布局，逐文件SHA、原生code_digest、实际transitive import路径均核验。缓存为 `code/RSmol/log/mizar_s3_residual_gate_eval_sources/<codeSHA>/`。
远程须保有该Git object；浅克隆缺历史时补齐。`--source-revision`可指定内容完全匹配版本，SHA检查保持。

GPU核验官方18项release资产，以原loader继承454状态并注册一次适配参数，再strict覆盖459项checkpoint。
覆盖后不再enable_training／enable_adapters，保留训练后的循环层、后接可训练层、两个独立gate与两个bias；检查names／shape／dtype／finite／tied及恢复后逐tensor等值。
冻结CED、projector、embedding／tied head、其它层和final norm依各自parameter_role与官方逐值／digest一致；训练role不强制回官方值。
随后全模型eval／frozen，FP32数值保持。

## Git同步与六条提交命令

`sync_files.txt`列此次交付；`reference_dependencies.txt`列需随仓库保有的已有共享依赖和训练源码。
本地PowerShell仓库根，审阅后自行提交（助手未自动执行）：

```powershell
Get-Content code/RSmol/mizar_s3_residual_gate_eval/sync_files.txt | ForEach-Object { git add -- $_ }
git diff --cached --check
git diff --cached --stat
git commit -m "Evaluate three S3 residual-gate checkpoints on MMAU and MMAR"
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
READY_FOR_GPU只表示CPU header/runtime/source通过；GPU检查完整资产／tensor／CUDA，SUBMITTED只代表调度提交成功。
保留原 `RSMOL_CONDA_BASE`／`MELLOW_CONDA_BASE` 覆盖。单模型可显式覆盖 `--checkpoint`／`--runtime-config`／`--output-root`，仍只接受step4264及本路线；all不允许单checkpoint/runtime覆盖，非标准目录需同时明确runtime和output。

## 输出与续评

每模型在各自run下输出：

```text
<run>/eval/mizar_s3_residual_gate_eval_20261129_v1/
  mmau/model--step-4264/
  mmar/model--step-4264/
```

模型／任务／checkpoint隔离。`run_config.json`固定checkpoint/runtime/源码/数据/scorer/协议；`raw_generations.jsonl`逐题保存raw及实际输入指纹，另有progress、model_audit、evaluation_report和原官方预测／评分日志。
相同单项命令重跑只补剩余题；坏完整行、冲突progress、错身份、缺题／重复拒绝，仅恢复未写完末行。完整1000且无skipped后评分，官方scorer成功／完整分母及evaluation_report PASS才完成。
延续此前MMAU/MMAR行为，续评／重评分仍加载模型核验。
日志 `code/RSmol/log/mizar_s3_residual_gate_eval/ms3gate-<model>-<task>-<tag>.JOB.log`；同目录timestamp `.submission.json`记录每模型预检、每项确切路径与vc返回。

## 本地验证边界

入口 `tests/validate_mizar_s3_residual_gate_eval.py`，报告 `audit_reports/mizar_s3_residual_gate_eval_validation.json`。
真实小30层Llama eager／SDPA对三模型验证非零且彼此不同的gate／bias独立残差公式、38／38／40轨迹、后接层单次、final norm一次、无跨forward状态；实际479／383／384前两答案logits／argmax与未来因果性。
严格加载保留全部训练role，错误state／冻结漂移拒绝；实际loader覆盖零初始化适配器的控制流用明确官方资产／CUDA CPU夹具。
真实本地release tokenizer验证统一EOS／PAD／截断；真实24s双声道16k音频验证中心20秒、短右补零、六任务同实际输入指纹和每题一次编码。
六项完整1000题runner、13题中断后补987、raw原样预测／完整分母／坏行拒绝用明确模型／音频／parquet夹具；Git object／外层依赖篡改拒绝、Bash／quoted args真实执行，vc仅模拟。
本地不读取远程三个生产checkpoint／音频，不把CPU测试当CUDA／4090显存速度或正式分数通过。
