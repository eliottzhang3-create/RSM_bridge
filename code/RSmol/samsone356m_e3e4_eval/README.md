# Samsone356M E3/E4：三个模型、十二项独立评测

本地仅编辑核心代码，经用户 GitHub 同步远程 Linux；权重、音频、生产执行均在远程。本包隔离旧训练和旧评测。

| key | schema | architecture |
|---|---|---|
| baseline_e3e4 | 503 | MeSH R2M5，无新增声学分支 |
| acoustic_e3e4 | 501 | 全选项标签及正文 Query，masked150 QKVO |
| repool_qo_e3e4 | 502 | Question/选项正文 Query，local30、独立 P2、learned sigmoid gate |

三者都是物理32层、逻辑47层、5槽6路由，无 LoRA。501 历史目录名含 loop2_lora4，不代表当前模型有 LoRA。

## 绑定 checkpoint

- `baseline_e3e4`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_e3e4_baseline_5slot_fp32_2epochs_gbs128_v1/formal_20261224_005544997685575/formal/checkpoints/model--step-4264.ckpt`
- `acoustic_e3e4`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_e3e4_5slot_fp32_2epochs_gbs128_v2/formal_20261223_234153122706875/formal/checkpoints/model--step-4264.ckpt`
- `repool_qo_e3e4`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_5slot_fp32_e3e4_2epochs_gbs128_v1/formal_20261224_005556463771862/formal/checkpoints/model--step-4264.ckpt`

共同只读495初始化来源：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt`。需要保留这份来源供 CPU/GPU 身份核验。来源是模型初始化，不恢复其 optimizer/RNG/游标。三个最终4264属于额外 E3/E4 两轮的独立任务；不与来源4264混淆。来源按原五组、原 geometry/LRs 核验，目标按7/9/11组核验。发布祖先仍需要 `models/Samsone/samsone_356m_model_bf16.ckpt`。

## 推理和评分

MMAU test-mini1000、MMAR1000、ADQA完整3000、MMAU-Pro MCQ4592；每模型9592题，合计28776题。MMAU维持原reader的文件优先/Parquet原编码音频回退；原 native FP32 MMAU/MMAR 参考目录默认 `outputs/RSmol/samsone134m_eval_fp32_v1/float32`。ADQA保留 v3 评分。Pro沿原已封存清单，5305源/713排除/5039音频，seal `ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42`。Pro沿原MMAR string_match，生成正文、GT和全部选项原样输入，不先抽字母；这是迁移MCQ分数，不是官方完整MMAU-Pro分数，不需要NV-Embed/Qwen/NLTK。

固定 FP32/batch1/seed1234/eval/inference_mode/greedy1beam/max100/EOS0/noAMP-TF32/noKV；每token从完整prefix重算，prefix+100≤8192，不截断。评测原选项顺序，不调用训练E3/E4重排。SoundFile/逐声道16k sinc→mono→每段前30秒/右补480000；每题1–3段原序一次batched Whisper，原native50/P1/SEP前缀保持。

501从自身精确训练类恢复已学Norm/QKVO，所有选项标签及正文查询，原X2供第二遍路由。502从自身精确类恢复已学Q/K/Norm/P2/gamma，不在最终恢复后复制P1→P2或重置gamma。Question=-1/选项正文原槽ID/其他=-2经实际推理normalization和完整BPE offsets定位；纯标签、cue、生成后缀、Audio/SEP不查询。masked local30保留原1500窗口位置和padding贡献，`Cnew=Cnative+nvalid/30*(attended-validmean)`，`sigmoid(gamma)*(P2(Cnew)-P2(Cnative))`只注入第二遍Audio，write1/read_final query仍原X2。完整Prompt跨轮反馈，不能称Prompt内单遍严格因果。P1一次，P2每完整forward两次。

首题/首双/首三3步独立MeSH与分支方程logits/argmax参考及带观察/原生完整生成parity；临时hooks成功失败都移除。空/非法答案计错，音频/执行失败停止续跑，不跳题缩分母。输出按模型/精确formal/step/task隔离，锁、逐行fsync/checksum、断尾先备份、同身份只补连续后缀，完成重提不生成。

## 同步和提交

本地审阅并同步清单包含必要核心依赖；本助手不自动stage/commit/push。

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_e3e4_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated E3 E4 three-model evaluations"
git push
```

远程RSLAM根目录执行。模型组入口和单项入口为替代方案，不要重复提交。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh all --preflight-only
```

CPU准入每次只载一个模型，四个catalog共享，三模型全部释放后才提交。`--check-args`标准库零资产零vc；`--preflight-only`完整CPU检查零vc。GPU每任务pdgpu-3090/1GPU8CPU32G/1node/原镜像/mellow_c8204d8/TF4.54.1，保留CUDA容器隔离，只许一张可见卡才用cuda0。CPU模型失败只阻其四项，数据失败阻对应task，vc失败继续其他、总体非零。

逐模型提交，每条四项：

```bash
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh baseline_e3e4
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh acoustic_e3e4
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh repool_qo_e3e4
```

或逐项十二条：

```bash
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh baseline_e3e4-mmau
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh baseline_e3e4-mmar
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh baseline_e3e4-adqa
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh baseline_e3e4-mmau_pro_mcq
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh acoustic_e3e4-mmau
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh acoustic_e3e4-mmar
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh acoustic_e3e4-adqa
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh acoustic_e3e4-mmau_pro_mcq
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh repool_qo_e3e4-mmau
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh repool_qo_e3e4-mmar
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh repool_qo_e3e4-adqa
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh repool_qo_e3e4-mmau_pro_mcq
```

也可以只运行一次全部十二项：

```bash
bash code/RSmol/run_samsone356m_e3e4_eval_3090.sh all
```

## 结果和恢复

输出根 `outputs/RSmol/samsone356m_e3e4_eval_fp32_step4264_v1/<model>/<formal>/step-4264/<task>`，各自保存raw_generations.jsonl、run_config/input_catalog和evaluation_report，job/log也按模型task分开。中断后用原提交入口/原身份继续；不要手动合并不同模型结果。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash samsone356m_e3e4_eval/run.sh summarize all
bash samsone356m_e3e4_eval/run.sh summarize baseline_e3e4
bash samsone356m_e3e4_eval/run.sh summarize acoustic_e3e4
bash samsone356m_e3e4_eval/run.sh summarize repool_qo_e3e4
```

CPU复评分 `bash samsone356m_e3e4_eval/run.sh score --source-output-dir <实际task输出目录>`；Pro/ADQA score和全部summary只读保存结果，无需模型、源checkpoint或音频。MMAU/MMAR原官方CLI依旧需要已有评分依赖。跨模型summary核原始输入/音频处理/提示一致后，给501−503、502−503准确率百分点；参数数量和计算量不同，不能称等算力对照。

## 本地验证范围

`tests/validate_samsone356m_e3e4_eval.py`使用已有离线CPU依赖；模型用真实tiny32和真实producer更新，final4264头部为明确合成夹具。全5305来源/5039微型WAV和28776结果夹具走真实reader/scorer/journal；生成/GPU环境/vc接口为明确mock。未读取远程生产权重或全库真实音频，未执行CUDA/测显存吞吐准确率/真实vc。最终验证证据见 `audit_reports/samsone356m_e3e4_eval_validation.json`。

最终离线CPU完整33/33、0skip通过，入口850.624秒；来源1053份保持、源码测试期间稳定、Python3.10 AST/Bash/标准库预览均通过。生产实现身份 `57791a3ce7a6a396ae0ad3f5c0c5eb0285ac9a7dcb808a1372b843b1f6c48dc4`。
