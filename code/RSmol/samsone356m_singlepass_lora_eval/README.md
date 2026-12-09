# Samsone356M 单遍LoRA：MMAU test-mini / MMAR / ADQA

独立评测包，固定 `singlepass_lora_baseline` 的 schema7 完成checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_singlepass_lora_baseline_fp32_2epochs_gbs64_v1/formal_20261208_134232441835190/formal/checkpoints/model--step-8526.ckpt
```

Windows本地维护核心代码，经GitHub同步，服务器读取权重、数据、音频和运行。此包不修改原训练、其他模型的eval注册、ADQA v3评分或共享vendor；不会使此前三模型ADQA的源码身份变化。不搜索latest，不恢复训练状态。

## 模型恢复与缓存

先严格加载原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 转FP32，再安装训练原 `SinglePassDecoder/PrimaryLoRALinear` 并恢复全部训练state。检查schema7、精确route、step8526、2epochs/完成游标[2,0]、保存recipe与实际rows重算geometry及总步数、完整合同checksum、AdapterConfig及初始化SHA。历史训练代码/数据seal只记录溯源，不拿当前eval代码SHA替代训练SHA，也不重新扫描S2。

全部32层七投影 `q/k/v/o/gate/up/down` 各一组primary LoRA：rank16/alpha32/scale2/dropout0，共224个投影；完整训练后的projector加载。模型state键/shape/dtype/finite、冻结原矩阵/norm/Whisper/SEP/embedding/head原值与冻结checksum、加载后逐值一致、绑定embedding/head全部检查。缺失、额外loop bank、错误rank/路线/schema或冻结值改变拒绝。优化器/moments/scheduler/RNG不恢复，checkpoint使用CPU weights_only mmap加载，并在加载/哈希前后核对stat，记录实际checkpoint SHA。

恢复后仅切换decoder的forward类为原生 `LlamaModel`，不复制、重置、合并或替换任何已加载Parameter。32物理层0..31各一次、一次final norm、32槽原生KV缓存，原RoPE和因果语义。全部参数frozen/eval/FP32。不是Suffix循环，也没有loop_t2/t3、回环矩阵或门控。

首题prefill＋两增量与真实schema7训练 `SinglePassDecoder` 无cache完整重算比较，FP32 rtol/atol1e-4且top1相同；参考为浅复制decoder共享不可变参数，不额外复制整套GPU模型。仅此参考探针需要Question/Options的完整BPE边界和训练decoder1000宽保护；正式生成不切段、不套训练500-token限制、不截断，检查完整prompt+100在原8192上下文内。

逐步检查层顺序、一次norm、有限FP32 logits、32个等长KV槽；首题另比较有/无只读观察的完整tokens、文本、prompt IDs和prefix。异常后清理hook和generate覆盖。正常每题一次audio encoder/projector，首题参考和重复观测另计。

## 保持此前推理与评分协议

- FP32、batch1、seed1234、eval/inference_mode，无AMP/TF32；原镜像及既有 `mellow_c8204d8` / Transformers4.54.1。
- SoundFile float32→各声道先16k重采样→mono→首30秒或右补480000→原Whisper50及两个learned SEP。
- 同一固定选项序prompt builder，原Samsone小写/ASCII规范化，精确追加 ` answer: `；无额外聊天或reply-only模板、题后EOS、固定256 padding。
- 原公开Samsone API/HF greedy，单beam、KV缓存、max_new_tokens100、EOS0、原映射/decode/strip；GT不传入generate。

| 评测 | 输入及分母 | 评分 |
|---|---|---|
| MMAU test-mini | `data/MMAU_test_mini`，完整1000题，Parquet物理序/官方ID及原音频优先规则 | 原 `evaluation.py`，原生成文本原样交付，不去标签、不改写 |
| MMAR | `data/MMAR`，完整1000题、metadata原序及空槽编号 | 原 `code/evaluation.py`，原生成文本原样交付 |
| ADQA | `data/ADQA/eval.jsonl`，完整3000题、原顺序/重复项/空槽 | 直接复用已验收 `adqa_choice_exact_text_or_explicit_label_v3` 本地Top1；不是官方脚本 |

ADQA保留 `eval_0371` 的空a槽、b Entered、c Did not enter；空槽选中计无效，所有3000题留在分母。重复GT正文支持所有同文位置；正文优先解决音乐音名与裸标签冲突，唯一原生规范化别名映射回原候选，CSV保留Unicode原文。解析函数不读GT。未知、多答、解释、冲突和空答不猜答案，CSV无效行留空并报告submission_ready=false。

MMAU/MMAR直接复用现有数据审计与比较器，默认参考根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32
```

需要 `mmau/`、`mmar/` 各自成功的完整1000题 `run_config.json`、`input_catalog.json`、`evaluation_report.json` 及官方评分PASS。逐题核对ID/原题/选项/原metadata/prompt/音频内容与metadata/scorer/FP32协议。不要求不同模型checkpoint或audio prefix相同。可用 `--reference-root` 指向已成功的原356M结果根，不绕过缺失/失败参考；ADQA无此历史参考依赖。

## 本地同步

审阅同步清单后在Windows仓库根自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_singlepass_lora_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema7 singlepass LoRA evaluation on MMAU MMAR and ADQA"
git push
```

## 远程提交

每项 **pdgpu-3090 / 1GPU / 8CPU / 32G / 1node**。仍使用镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，通过vc wrapper，不能在登录节点直接跑CUDA。

一次提交三项（三个独立单卡任务，合计申请三张卡）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh all
```

或者分别提交，与all二选一，避免重复排队：

```bash
bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh adqa
```

无ML/无资产预览，或仅CPU完整准入、不提交：

```bash
bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh all --preflight-only
```

all只加载一次CPU模型，在同一实例上逐项检查完整数据catalog及原生题面，随后释放再提交。共享模型失败零vc；某数据集/参考或提交失败独立记录，其余通过项仍可提交。CPU准入中ADQA保持分阶段全集错误汇总，原音频内容SHA不会全库解码；GPU计算节点再次严格加载、核对提交时checkpoint/source/catalog/metadata/scorer/prompt身份，不允许输入在排队期间变化。

MMAU/MMAR持久化catalog只保存相对配置 `audio_root` 或 `dataset_dir` 的完整音频路径，并记录 `audio_path_scope`；推理实际路径仍由原reader逐题解析。这样登录节点与计算节点的home挂载别名不会改变catalog摘要。保留原metadata、全部音频内容SHA、source kind、文件相对目录和题面；根目录之外的文件保留绝对身份，不按basename或路径字符串前缀猜测等价。ADQA已有dataset-relative身份，保持原样。报告同时记录新 `catalog_path_policy` 和旧绝对路径摘要 `legacy_absolute_catalog_sha256` 以便诊断；摘要不一致的异常现在包含expected/actual。

支持全局 `--output-root`、`--checkpoint`、`--initial-checkpoint`、`--reference-root`，checkpoint覆盖仍须同schema7/route/step等合同。单项可覆盖 `--dataset-dir --metadata-json --audio-root --parquet --evaluation-script --output-dir`；ADQA只使用dataset-relative音频及固定v3评分，拒绝不适用的parquet/audio-root/evaluation-script参数。

## 输出与恢复

默认输出总根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_singlepass_lora_eval_fp32_step8526_v1/singlepass_lora_baseline/formal_20261208_134232441835190/step-8526/
    mmau/
    mmar/
    adqa/
```

提交报告和JOB日志在 `code/RSmol/log/samsone356m_singlepass_lora_eval/`。每项保存完整身份、input_catalog、raw_generations/progress JSONL、evaluation_report；MMAU/MMAR另保存原官方预测及official_evaluation.txt，ADQA保存predictions.json/csv与scoring_report。身份统一JSON往返，避免HF配置整数键转字符串影响续跑。

沿用原storage的输出锁、逐题fsync/checksum、partial尾先备份与raw/progress恢复；中断后重跑相同单项提交命令补缺，完整后复用原生成记录评分。错误完整行、数据/权重/源码/环境身份改变拒绝混用；如需新身份，换新 `--output-root`，不覆盖旧结果。

ADQA完整结果可独立CPU重评分，无ML、音频或权重读取：

```bash
bash code/RSmol/samsone356m_singlepass_lora_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_singlepass_lora_eval_fp32_step8526_v1/singlepass_lora_baseline/formal_20261208_134232441835190/step-8526/adqa
```

完成标准：evaluation_report PASS且rows_completed为1000/1000/3000；MMAU/MMAR official_evaluation PASS且reported_rows1000；ADQA scoring PASS且total3000。READY_FOR_GPU只代表CPU准入，SUBMITTED只代表入队，PASS不代表模型准确率达到某阈值。

## 验证边界

本地验证入口为 `tests/validate_samsone356m_singlepass_lora_eval.py`，报告同前缀 `audit_reports/*_validation.json`。真实ADQA验收入口 `tests/validate_samsone356m_singlepass_lora_eval_real_adqa.py`，使用用户提供的同副本，报告 `audit_reports/samsone356m_singlepass_lora_eval_real_adqa.json`。

真实小native32/224组LoRA、完整34111词表/BPE、非零LoRA对原训练decoder及独立有效矩阵合并参考、eager/SDPA六步cache、多长度、真实960维15:5GQA和生产meta库存、实际schema7序列化/加载拒绝、真实WAV前端/HF EOS/max100、三套完整1000/1000/3000 reader/scorer/journal与恢复、实际Bash链/资源及无ML预览均验证。实际音频特征/encoder、初始生产checkpoint准入、vc/conda及完整cohort生成是明确夹具；不把夹具正确率写成模型分数。

真实ADQA再次比对原metadata、每段音频SHA/catalog及3000题原生token摘要，保留11913非空候选的五类正文/别名/标签自检、空槽无效、完整3000控制流与续跑。初始审计已完成全3000音频原生解码处理，本次内容与音频处理代码不变。未访问远程checkpoint、运行CUDA或真实3090；无依赖安装/联网/自动stage/commit/push/任务提交。

最终完整CPU回归 **14/14通过、0skip**，实际5000行合成cohort及三个中断/完成后续跑均通过，运行期间源码保持。真实ADQA3000题验收通过；另用本地官方MMAU/MMAR各1000条metadata检查全部原生prompt和所有可能首题的参考边界，含52个音频/SEP位置的最大宽度分别178/245，ADQA为311，均无需截断。此metadata检查不冒称已检查远程音频/Parquet物理序或参考资产。590份既有来源文件原字节保持，旧RM全文仅前插保留。

验证报告保留首轮max100测试夹具沿用旧假分词器末尾ID假设的失败；修正为真实BPE题末空格token后完整回归全部通过，未放宽生产EOS/max100协议。最终交付检查在 `audit_reports/samsone356m_singlepass_lora_eval_delivery.json`，同步清单包含新包及全部实际依赖。

2026-12-09跨挂载路径修复：用户MMAR在计算节点通过数据审计/历史参考对比，却于load_model之前因catalog摘要不同失败。新增提交绑定把旧reader解析后的绝对audio_path也纳入摘要，未考虑节点挂载别名；ADQA已有相对路径所以没有这处问题。修复仅限本包catalog描述/错误诊断，不改共享reader、模型、推理或评分。离线两个目录下的相同完整1000题复现“旧参考PASS而旧摘要不同”，修复后新摘要相同、实际读取路径各自正确，跨目录完整运行/完成后续跑通过；音频或metadata改变仍拒绝。专项5项、最终完整 **19/19项CPU回归（0skip）** 及真实ADQA3000题复核均通过；详见最新validation/real_adqa/delivery报告，尚未远程重跑。

本次MMAR失败位于claim_output和模型推理之前，没有生成记录，可在同步后只重提 `mmar`，无需删除结果。MMAU/ADQA若仍在运行，等其结束再同步本次代码；任务结束时会复核源码身份，中途git pull会使既有任务拒绝源码变化。已有其他成功或部分旧版输出不会自动迁移成新版身份，需保留原版本继续运行或使用新的output-root；不要直接对已有结果执行新版all。
