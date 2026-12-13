# Eureka：L9～L22三遍 Audio-only KV delta＋三出口 LogitNorm

2026-12-13按用户要求直接修改本包和原入口；目录/入口仍沿用旧名字，实际架构为下述L9～22三遍，旧L9～15层内attention2及L18～26两遍已移除。
本地Windows维护核心代码→用户GitHub同步→远程Linux持有发布权重、封存S2、录音和GPU。没有自动安装、同步提交或启动远程任务。首次训练从models/Eureka原发布Eureka-Audio-Instruct开始。

## 结构与固定Audio KV

1-indexed含端点：Front=L1～8，Core=L9～22（14物理层）三遍，Coda=L23～28（6物理层）。每个block完整执行一次原Qwen3 Attention/残差/FFN，保留2048维、6144MLP、16:8GQA/head128、Q/K norm、原RoPE和151936词表及绑定head。

第一遍完整序列；每个Core层保存自己首次post-QKnorm/RoPE的Audio K/V，clone独立存储并保留autograd图。第二、三遍仅对全部非音频位置重新计算完整block，以原位置顺序拼接首次Audio KV和本遍新nonaudio KV，不混入首遍Question/Options/答案KV。相同首次Audio KV供两次重复使用，无跨forward缓存、无append、无detach。

**仅token_type_ids==3为Audio**；audio_start/end、音频前面的user/模板token、Question、Options、全部原生模板/空think衔接、最后首答案预测位和完整Answer/EOS都是nonaudio。它们在第二、三遍均更新。Audio在Eureka序列内部，因此按真实索引gather Query、scatter KV，并按全局query/key位置构造因果mask；不能冻结整段Prefix或使用局部query编号。

```text
U1 = Front(X)[nonaudio]
Y1_full = Core_primary(Front(X))
Y1 = Y1_full[nonaudio]
U2 = U1 + sigmoid(b2) * RMSNorm(P*(Y1-U1)) + e2
Y2 = Core_pass2(U2, first_MAIN_Audio_KV_per_layer)
U3 = U2 + sigmoid(b3) * RMSNorm(P*(Y2-U2)) + e3
Y3 = Core_pass3(U3, same_first_MAIN_Audio_KV_per_layer)

T1 = Coda(Y1_full) -> FinalNorm -> head
T2 = Coda(scatter(first_L22_Audio_hidden, Y2)) -> FinalNorm -> head
T3 = Coda(scatter(first_L22_Audio_hidden, Y3)) -> FinalNorm -> head
```

P共享2048×2048无bias单位阵初始化；回环RMSNorm共享gamma1、eps1e-5。b2/b3独立逐通道logits初始−1/−2（有效sigmoid约.268941/.119203），e2/e3独立全零。残差基点始终同遍输入U，delta同遍Y−U，先P再RMSNorm、再gate。回环只用于nonaudio，不额外加token；Coda不回流Core，三个出口分别取未经下次重入的Y。

训练8+14×3+6×3=68次block/attention/FFN、两次重入、三次FinalNorm；T3-only前向8+42+6=56次block、一次FinalNorm。各出口Audio行使用相同首次L22 Audio隐藏，再由共享完整Coda处理。

## 冻结、LoRA与精度

全部原Parameter保持冻结/eval：Whisper、完整音频MoE路由/experts/末端投影、Qwen3原矩阵及norm、embedding/绑定head/FinalNorm。只有原生冻结前端no_grad；decoder各路径和复用Audio KV继续可微。

| 路径 | 投影 | rank/alpha/dropout |
|---|---|---|
| 全28层primary首次路径与共享Coda | q/k/v/o/gate/up/down | 16/32/0 |
| L9～22 pass2 | 同七投影，独立bank | 16/32/.05 |
| L9～22 pass3 | 同七投影，独立bank | 16/32/.05 |

Base＋当前唯一bank，不叠加primary与repeat。A Kaiming、B0；先按原Eureka单遍顺序初始化全部primary，extras在fork CPU RNG内初始化。primary原值和安装后CPU RNG保持可比。
可训练primary17432576＋两repeat17432576＋P/norm/双gate/双bias4204544＝**39069696**；原参数可训练0。
BF16原模型/前向与低秩矩阵乘法；新增master/梯度/AdamW moments FP32，norm/gate/重入残差/LogitNorm/CE FP32累积后回BF16。SDPA，无flash-attn/TF32/GradScaler/activation checkpoint，外部use_cache=False。

## 原生输入与损失

原封存Samsone S2 data/Mizar/s2_samsone_paths_filtered_v2、原样本/问题/选项/完整答案及录音映射保持；Eureka原tokenizer/chat template/enable_thinking=False，完整录音SoundFile FP32→mono16k→pad1280→原NumPy mel128/chunk3000，不套Samsone30秒/audio50/ASCII小写清洗。micro1无padding，完整上下文超32768明确失败，禁止截断；没有额外reply-only指令。
原native generation prefix保持，完整答案后一次EOS151645；首答案预测位置为最后prompt token，其label仍−100。有效选项裸字母用完整Eureka tokenizer校验单token/前缀一致，首监督token必须为原gold字母；空槽排除、同正文case/空白等价的gold集合保留，解析不改题面或答案。

```text
L_letter = sum_samples(.07 LN_CE_T1 + .29 LN_CE_T2 + .64 LN_CE_T3) / N_actual
L_text   = sum_T3_raw_remaining_answer_token_CE / U_actual
L_total  = L_letter + 1.0 * L_text
```

**R=3.5195，tau=1/R**，沿用用户指定Samsone参考配方的固定超参数，未声称完成Eureka标定。仅首字母读出位置的有效选项logits去均值，范数>1e-4时缩放到R、加回均值并可微scatter，其余完整151936 logits保持；小范数原值保持，范数分母完整梯度不detach。CE为全词表gold集合CE，不是仅选项softmax。
三个出口都监督首字母；仅T3首字母后分隔符/正文/EOS使用原始logits普通CE，首字母不重复计入正文项。head仅计算这些受监督前驱位置，正文按64位置分块避免完整prompt×词表张量。
N/U独立覆盖整个update所有rank/GA的真实样本数/剩余答案token数；world/N、world/U抵消DDP平均，不额外除GA。空rank/dummy仅参与通信，贡献和分母均0。推理只用T3原始logits，无R缩放。

## 训练、checkpoint与结果

8×pdgpu-3090/64CPU/256G/1node，镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1，Eureka环境、Transformers4.57.6。
**1 epoch、seed1234、micro1×GA4×8＝GBS32**，逐轮精确shuffle、不补样或丢尾。LR首1e-6→ceil5%warmup至1e-4→cosine最后1e-5。矩阵WD.01；新增norm/gate/bias WD0，两组同LR。AdamW(.9,.999)/eps1e-8，全部GA/DDP后对新增参数统一clip1、非finite失败。
N由服务器seal重核；若N272824则8526updates、warmup427、尾24样本、半轮/末轮保存4263与8526。完整schema5保存全部state、独立banks/P/norm/双gate-bias、具名AdamW/调度游标/各rank RNG、代码/发布权重/输入索引/数据/环境合同。旧schema4/其他架构checkpoint拒绝；首次必须新训练，只有本版同合同最新未完成checkpoint可resume。
输出锁、原子保存、metrics恢复备份/回退、覆盖检查和冻结值最终验证保持。默认shared读取；--audio-read-mode stage可后台原字节tmpfs复制，需全量+64GiB，完整后更新边界切换、按owner token清理。CPU准入仅seal/stat/tokens和模型，不全库预解码录音。
metrics每25步打印并逐步落盘total/三出口letter CE/letter_loss/text_loss、实际N/U、原始选项模长/均值/label mass/准确率/小模长比例、梯度/LR/耗时/显存与循环诊断。完成须training_report.json.status=PASS、epochs1/完整覆盖/精确total_steps/最终checkpoint逐值重读。

## 同步与正式提交

入口保留原文件名，资源和新架构由--check-args及run_config明确记录。先本地仓库根：

```powershell
git add --pathspec-from-file=code/RSmol/eureka_s2_l9_15attn2_l18_26x2_options_answer/sync_files.txt
git diff --cached --stat
git commit -m "Train Eureka L9-22 three-pass Audio-KV delta with LogitNorm for one epoch"
git push
```

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh
```

自动激活Eureka，完整CPU准入通过后一次vc，再计算节点复核/torchrun8。纯预览/仅CPU准入：

```bash
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh --check-args
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh --preflight-only
```

默认输出：/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_l9_22x3_audioKV_delta_logitnorm_r16a32_bm1m2_bf16_1epoch_gbs32_8gpu3090_v1/formal_TAG/formal。
日志仍在code/RSmol/log/eureka_s2_l9_15attn2_l18_26x2_options_answer/。恢复命令仅指本版原outer root：

```bash
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh \
  --resume-checkpoint /absolute/path/to/formal_TAG/formal/checkpoints/model--step-4263.ckpt
```

后续生成评测需schema5和Audio-only三遍结构的专用恢复，旧eval不可直接加载本checkpoint。

## 本地验证边界

使用已有本地CPU隔离依赖运行tests/validate_eureka_hybrid_options_answer.py；新报告audit_reports/eureka_l9_22_audio_delta_logitnorm_validation.json，旧报告仅记录旧实现。独立dense QKV/原QK norm/RoPE/显式因果softmax/FFN/回环三出口及全部梯度、Audio-only复用与非detach、原native tokens/标签/primary初始化、全词表LogitNorm及双分母、真实BF16反向和两进程Gloo断点恢复为主要验证项。
测试小Qwen3-28/Whisper2/MoE和完整tokenizer/head/WAV；生产库存用meta。权重/封存生产数据/vc/调度边界使用显式小夹具；CPU音频ABI适配仅测试。未加载远程生产权重或运行CUDA/NCCL/3090，显存、吞吐与收敛由真实作业确认。

最终完整本地离线CPU **18/18通过、0skip**，主体86.934秒、含交付检查92.853秒。生产源码身份`1d22298c4097f99b4ad9e59c1ef662134355f50663935530228c3bc3bbf602d5`。包括实际2048/6144/16:8GQA的BF16三遍反向、实际双Gloo进程全局N/U及一次clip手算对照、完整trainer一轮/尾批空rank/中断恢复的模型与AdamW和各rank RNG逐值一致。94份既有参考源码保持、16份Python3.10语法及Bash提交夹具通过。
开发期最后的独立监督位置测试曾因参考decoder未启用BF16 autocast失败；统一测试精度后原严格误差标准通过，生产算法未因此调整；历史保留在验证报告runs。
