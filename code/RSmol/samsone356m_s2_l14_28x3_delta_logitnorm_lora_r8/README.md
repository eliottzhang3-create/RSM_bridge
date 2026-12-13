# Samsone356M：L14～28三遍 delta reentry＋LoRA8/16＋三出口LogitNorm

本包从 `samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias` 复制隔离，只借用 `samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0` 的回环残差数学结构。旧训练/标定/评测代码保留。Windows本地维护源代码→用户GitHub同步→远程Linux持有生产权重/封存S2/音频/GPU；没有自动安装、联网、stage/commit/push或提交任务。

## 最终固定架构

Front为L1～13，Core为共享L14～28（15层）三遍，Coda为共享L29～32（4层）。原concat gate移除；第一遍直接产生Y1。所有有效序列位置参与重算，不划分语义Prefix/Suffix，不跨遍复用KV，不改变原位置编号和因果关系。

```text
U1 = Front(X)
Y1 = Core_base(U1)
T1 = Coda(Y1) → FinalNorm → lm_head

U2 = U1 + sigmoid(b2) * RMSNorm(P(Y1-U1)) + e2
Y2 = Core_base+LoRA2(U2)
T2 = Coda(Y2) → FinalNorm → lm_head

U3 = U2 + sigmoid(b3) * RMSNorm(P(Y2-U2)) + e3
Y3 = Core_base+LoRA3(U3)
T3 = Coda(Y3) → FinalNorm → lm_head
```

重要边界：残差加回的是上一遍**输入U**，delta是同一遍**Y-U**；先Linear P再RMSNorm，再逐通道sigmoid gate。T1/T2出口取未经下一遍reentry修改的Y1/Y2，Coda不回流Core，使用非原地计算且保留完整梯度。

- P：共享960×960 Linear、无bias，初始单位矩阵。
- 回环RMSNorm：共享gamma1，eps1e-5。
- b2/b3：独立960维gate logits，分别 **−1／−2**；初始有效gate约0.268941／0.119203。不是将有效gate设为负值。
- e2/e3：独立960维次数偏置，全零，每次回环入口加一次，广播全部有效位置，不新增token。
- 仅L14～28七projection：q/k/v/o、MLP gate/up/down，第二/三遍独立LoRA bank，**rank8/alpha16/scale2/dropout0**。A独立Kaiming随机、B0，安装不改变母本RNG；第一遍和Front/Coda无LoRA。基础LM仍训练，不使用参考残差脚本的all-layer primary LoRA或LoRA-only冻结配方。
- 双LoRA4070400参数，回环P/RMSNorm/双gate/双e926400，新增模块合计4996800。原基础Parameter对象、state键、embedding-head绑定保持。

训练共13+45+12=**70block/2次reentry/3次FinalNorm/3次head**。只推理T3为13+45+4=**62block**。T1初始可与原发布完整32层单遍前向对照，但三遍整体不要求等价旧concat gate架构。

## 初始化、训练范围与超参数

从原始发布权重重新训练：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
SHA256 8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8
```

完整strict加载所有原模型值后才安装新回环/LoRA。拒绝将旧项目checkpoint作首次初始化；本新实验自身支持完整续训。

| 模块 | 训练性／LR组 |
|---|---|
| Whisper/audio encoder | 冻结、eval |
| embedding与绑定lm_head | 冻结，保留同一个Parameter |
| learned SEP | **训练**，常规组 |
| projector、全部32层基础LM及norm、FinalNorm | 训练，常规组 |
| 双LoRA、P、回环RMSNorm、b2/b3、e2/e3 | 训练，gate组 |

常规组LR max1e-5/min1e-6；gate组max4e-5/min2e-6，ceil5%warmup+cosine。AdamW betas(.9,.999)/eps1e-8/weight_decay .01，全部新模块同gate组weight decay规则。

**max_grad_norm=1.0、L2**：每次update完成全部梯度累积与DDP同步、确认所有梯度有限之后，对全部可训练参数统一裁剪一次，再AdamW.step。不逐微批或分参数组分别裁剪。非finite明确失败，不推进optimizer。日志gradient_l2保留裁剪前范数，另记gradient_l2_after_clip、gradient_clipped和max_grad_norm。

其余沿用当前LogitNorm配方：8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8、3epochs/seed1234、micro2/GA4/GBS64、FP32/noAMP/noTF32/noGradScaler/noGradientCheckpoint/noCache，projector dropout .5。完整原封存S2 `data/Mizar/s2_samsone_paths_filtered_v2`，逐轮无放回、无补样/丢尾批，原生完整答案+单EOS、500-token上限/禁止截断。若N仍272824则4263更新/轮、总12789、warmup640、尾批56；服务器重新核N。

## 损失保持

**R=3.5195，tau只派生1/R=0.28413126864611454**，不重标定、不动态调整。

```text
L_letter = sum_samples(.07 CE_LN_T1 + .29 CE_LN_T2 + .64 CE_LN_T3) / N_actual
L_text   = sum_T3_raw_remaining_answer_tokens(CE) / U_actual
L_total  = L_letter + 1.0 L_text
```

三个LN CE只监督首个选项字母：有效选项去均值、r>1e-4归一化到R、分母完整梯度、小模长保留原值，可微scatter回填有效原槽，保持均值和非选项logits，完整34111词表gold集合CE。保留均值不表示Label Mass数值不变。正文仅T3原始logits，含首字母之后的分隔符、正文和EOS；EOS与PAD同token0按response/attention mask区分。

N/U分别覆盖本次update全部rank和GA；反向world/N及world/U抵消DDP均值，不再除GA。无NLL铰链/模长惩罚。当前封存S2四非空选项，loss核支持有效变长K和多gold；gold按原正文大小写/空白等价，不因ASCII清洗碰撞合并。题面/首字母因果、GT使用边界保持。

## 本地同步

仓库根PowerShell：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8/sync_files.txt
git diff --cached --stat
git commit -m "Add L14-28 delta reentry LogitNorm training with LoRA8/16 and clip1"
git push
```

## 远程正式提交

可直接正式训练，短测不是前置要求：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh
```

入口先CPU环境功能检查、封存数据/原录音映射/stat/原生BPE索引、完整模型严格准入；成功才一次vc，失败零提交。节点重新核验，原tmpfs后台复制原字节、完整后切换本地读，无全库音频预解码/内容hash；仅清理本作业owner/token匹配的tmpfs目录，不安装依赖。

默认独立输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
samsone356m_s2_l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1_fp32_3epochs_gbs64_v1/
formal_<tag>/formal/
```

`Submitted once`只代表提交。完成须training_report.json为PASS、完整3轮覆盖、optimizer_steps等于total_steps、冻结值保持、最终完整checkpoint逐值重载通过。

纯参数预览和仅CPU准入：

```bash
bash code/RSmol/run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh --check-args
bash code/RSmol/run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh --preflight-only
```

可选独立2更新短测，输出smoke_TAG/formal，通过为PASS_SMOKE，不自动串联正式任务，smoke checkpoint不作为正式初始化/恢复：

```bash
bash code/RSmol/run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh --smoke-updates 2
```

## 保存、恢复与推理

新schema103/独立route绑定循环14～28、delta公式与出口、rank8/alpha16、b2=-1/b3=-2、SEP训练/embedding冻结及clip1等完整合同。每半轮保存完整基础模型/双LoRA/P/norm/b/e、具名AdamW/调度游标/各rank RNG，保留最新4份。恢复严格核source/data/index/init/environment/冻值/head绑定/参数库存，拒绝schema101/102、旧参考残差路线或不同gate/clip/LoRA合同。

```bash
bash code/RSmol/run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh \
  --resume-checkpoint /absolute/path/to/formal_TAG/formal/checkpoints/model--step-N.ckpt
```

自动使用原outer输出目录；只恢复本实验最新完整未完成checkpoint，保留学得P/norm/b/e/LoRA，不重置optimizer/LR/RNG；日志超恢复点先备份回退，坏完整行拒绝。

`inference.py:load(args, trained_checkpoint, device)`严格恢复本schema，只读模型，不读训练库/恢复optimizer-RNG到模型。推理保留学得回环/LoRA，完整62block T3原始logits，**不应用R缩放**。母本实例内无cache完整前缀HF输入准备保持，复算全部位置，每题新状态/LoRA bank finally复位；现有旧schema评测入口不应直接强塞新checkpoint。

## 日志与验证边界

原metrics继续记录total/三出口letter CE/letter_loss/text_loss、实际N-U、原始模长及比值、原始Label Mass/准确率/低模长比例、两组LR、最慢rank耗时/吞吐/显存。新增gradient_l2_after_clip/gradient_clipped/max_grad_norm，gradient_l2为裁剪前。config_audit及first_gradient_rank记录基础LM/projector/SEP/FinalNorm与LoRA/P/reentryNorm/两个gate/两个bias梯度角色；B0首步A梯度为零是预期，之后A获得梯度。

本地只用现有CPU依赖：

```powershell
python -B tests/validate_samsone356m_l14_28_delta_logitnorm.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

完整结果与历史见audit_reports/samsone356m_l14_28_delta_logitnorm_validation.json。真实小native32/eager+SDPA/34111头/BPE/WAV/Autograd/AdamW及两进程CPU Gloo；小audio encoder/features、封存9条metadata和vc/conda为明确夹具。Windows测试用现有torchaudio ABI适配/文件rendezvous，不进入Linux生产。没有读取服务器生产权重/训练库或运行CUDA/NCCL，实际8卡显存/吞吐/收敛需远程运行确认。

最终完整 **20/20通过、0跳过**，测试主体121.556秒、总验收126.359秒；196份受保护原文件字节不变。覆盖与指定参考回环的FP64输出/全部回环参数梯度一致、非零LoRA的独立dense W+2BA全32层输出及全部可训练梯度、错误残差基点/delta/Linear-RMS顺序/出口负对照、T1原32层单遍对照、70/62轨迹及bank隔离/异常清理、SEP训练及encoder/embedding-head冻结、共享Coda梯度累加、全部微批后两组统一裁剪一次/非finite拒绝。真实两进程Gloo覆盖独立手算全局双分母与裁剪更新、完整3轮/1样本尾批空rank/轮内中断后模型和AdamW比较、独立2步smoke；新schema严格恢复拒绝旧schema/错b/clip/rank/alpha/缺P-gate-bias及原始logits/HF逐步生成对照通过。当前源码SHA256为 `5d6c53de80be557a691a4784ef138676d426529f94523526f78cbdaf40318b28`，首轮14项与最终完整20项历史均保留。
