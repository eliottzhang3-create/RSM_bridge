# Samsone356M S2 LoopedQwen：MMAU/MMAR完整评测

本包隔离新增，Windows本地维护代码→GitHub→远程Linux读取权重/数据/音频和执行。原训练、full/concat/Frozen Adapter及原生评测运行代码和恢复身份不改。提交入口 `run_samsone356m_loopedqwen_eval_4090.sh`，模型key `l14_25x3_loopedqwen`，不搜索latest。

## 固定 checkpoint 与推理路径

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_loopedqwen_fp32_3epochs_gbs64_v1/formal_20261205_232636931715154/formal/checkpoints/model--step-12789.ckpt
```

32个物理层，960维/15:5 GQA；L1～13得到anchor，原L14～25第一遍LoRA关闭；第二、三遍WorkspaceEntry＋12个mixer＋core LoRA，条件索引分别(0,1)/(1,0)；原L26～32的coda LoRA开启，final norm一次。共56次block/56逻辑KV槽。全序列audio/SEP/text统一递归，每个mixer读取上一遍最终L25状态。仅gs有tanh，gm/gamma/delta_kappa及RMSMatch严格复用原公式。六投影q/k/v/o/up/down、rank16/alpha32；七槽pass/rem表完整保存，正式固定T3。无Whisper中间记忆/额外音频回注/concat gate。

原模型全部冻结；新增7,807,488参数。schema4额外核对AdapterConfig/max_passes8/t_max3及完整表形状。S2 StrongAC直接答案＋AVQA，3epochs/GBS64；读取实际geometry重算，须总12789且完成[3,0]，历史N272824/4263步每轮。原初始化models/Samsone/samsone_356m_model_bf16.ckpt；离线SmolLM2-360M配置和完整tokenizer复用samsone356m_eval/assets/smollm2-360m。

先严格加载对应原发布初始化转FP32、安装原训练模块，再恢复训练state，最后适配cache。完整核对schema4/固定route/recipe/geometry/step/cursor/精度、保存合同自身checksum和初始化SHA、全部state键/shape/dtype/finite、冻结值/冻结checksum、embedding/head绑定及加载后逐值相同。两个schema4不能互换。历史训练源码SHA只记录溯源；不恢复optimizer/scheduler/RNG，也不扫描训练数据。checkpoint加载和SHA期间检测文件变化。

每个逻辑block独立KV槽，复用物理层Parameter和原layer_idx；prefill完整audio/SEP/text，增量仅新增文本，既有audio/SEP留在各逻辑槽中，原音频每题一次编码。首题prefill＋两增量对原训练decoder的no-cache完整重算（FP32 atol/rtol1e-4、top1相同），另核对有无只读观察的完整生成IDs/原文/prefix/文本tokens。参考浅复制decoder共享不可变权重，不额外复制完整GPU模型。正式每步检查完整层/LoRA或gate轨迹、一次norm、等长KV和有限FP32 logits；异常后清理观察hook/LoRA上下文。

## 与此前保持一致的评测协议

FP32参数/前向、batch1、eval/inference_mode、无AMP/TF32、seed1234。原SoundFile float32解码，各声道先16k重采样再mono，首30秒/右补480000，原Whisper特征、50audio和两learned SEP。原题/选项顺序及原生小写ASCII归一化、精确` answer: `，题后无EOT、无固定256补齐。

使用原公开Samsone API与HF greedy/单beam/cache，最多100新token、EOS0、原decode/strip；生成原文直接交原官方evaluation.py，不做字母likelihood/标签抽取/改写。MMAU1000按Parquet物理序/官方ID/ID.wav优先否则原bytes，MMAR1000按metadata原序保留空选项编号。空答计完整1000分母；坏题停止补缺，不跳题/换题。

默认reference-root `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`，含`mmau/`、`mmar/`下的run_config.json、input_catalog.json、evaluation_report.json，要求原完整1000题/官方评分PASS。逐题严格核对原题、选项、ID、prompt、音频内容、metadata/scorer摘要及原FP32生成协议；权重/prefix无需相同。也可显式`--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_eval_fp32_v1/float32`选已成功的原356M结果，不绕过缺失/失败参考。

相同评测协议不消除模型规模、训练数据与监督方式的差异；报告分别记录架构及训练溯源。

## 同步与远程提交

本地审阅后自行commit/push，工具不会自动暂存或提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_loopedqwen_eval/sync_files.txt
git diff --cached --stat
```

远程RSLAM根分别提交两项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_loopedqwen_eval_4090.sh mmau
bash code/RSmol/run_samsone356m_loopedqwen_eval_4090.sh mmar
```

或一次两项（与上面二选一）：

```bash
bash code/RSmol/run_samsone356m_loopedqwen_eval_4090.sh all
```

每项pdgpu-4090/1GPU/8CPU/32G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1，原mellow_c8204d8/Transformers4.54.1。all只做一次本模型CPU准入后独立提交两项。两模型共四项同时提交申请四张卡，也可逐项复用一张卡。

```bash
bash code/RSmol/run_samsone356m_loopedqwen_eval_4090.sh all --check-args
bash code/RSmol/run_samsone356m_loopedqwen_eval_4090.sh all --preflight-only
```

check-args无Torch导入、无权重/数据读取，仅预览参数和vc命令；preflight-only做CPU完整模型/环境/数据/参考检查，不提交GPU。READY_FOR_GPU只指CPU准入，SUBMITTED只指入队。允许单模型--checkpoint显式覆盖，仍严格校验注册route/step/recipe；--output-root改总根，单任务可--output-dir。

## 输出、恢复与完成标准

默认总根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_loopedqwen_eval_fp32_step12789_v1/`，下分`l14_25x3_loopedqwen/formal_20261205_232636931715154/step-12789/{mmau,mmar}/`。提交报告/JOB日志在`code/RSmol/log/samsone356m_loopedqwen_eval/`。

保留run_config.json、input_catalog.json、raw_generations.jsonl、progress.jsonl、evaluation_report.json、official_evaluation.txt，MMAU predictions_fixed_order.json/MMAR predictions_official.json。输出锁/身份冲突拒绝、逐题fsync、记录checksum、partial尾备份/续跑原样复用。中断后重跑相同提交命令补缺；完整1000后仍模型/输入准入，复用原生成记录只重跑官方评分。最终须evaluation_report.status=PASS、rows_completed=1000、official_evaluation.status=PASS且reported_rows=1000。

## 验证边界

两包共用tests/test_samsone_recursive_checkpoint_eval.py和tests/validate_samsone_recursive_checkpoint_eval.py；记录在audit_reports/samsone_recursive_checkpoint_eval_validation.json。真实小30/32层原生Llama、56/75槽、非零LoRA及学得gate、多长度eager/SDPA的增量/分块对原训练完整重算，实际LoRA上下文/逐bank路由及步骤tail排除、完整官方tokenizer/原HF生成、真实schema4序列化及拒绝、实际geometry、生产meta库存、四项各1000合成题原官方scorer、空答分母/续跑、真实Bash参数链/无资产预览。音频encoder/features、原权重准入、封存检查和vc为明确夹具；远程生产checkpoint/CUDA/4090显存吞吐及真实分数尚待远程运行。

最终完整离线CPU回归 **59/59通过、0skip**（约260秒），原43项及两包新增16项，validation_runs保留首轮测试漏导入storage的失败和最终完整复验。本地Python3.13/Torch2.15CPU/Transformers4.54.1；torchaudio扩展ABI适配仅限测试进程，无生产依赖改动。新增两包对保存身份统一JSON round-trip，覆盖真实HF配置id2label整数键写入后变字符串的续跑边界；真实checkpoint/config变化仍拒绝，不删字段或放宽校验。

2026-12-06：本两包评测改为每项单张4090，8CPU/32G/1node及全部推理/数据/评分设置和默认结果根保持。新入口为上面的_4090.sh；旧_3090.sh兼容入口也调用同一提交器，当前同样提交pdgpu-4090。提交器源码变化受原source身份校验；如已有旧版本输出，遇身份冲突请用新的--output-root保存本次结果，旧记录不会被覆盖。

本次4090资源调整的4/4定向提交/入口/身份测试通过，0skip；此前模型数值及四项评分的59项完整CPU回归记录保留，未重复执行无关模型测试。
