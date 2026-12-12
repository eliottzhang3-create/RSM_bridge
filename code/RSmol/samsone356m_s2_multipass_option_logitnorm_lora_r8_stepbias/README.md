# Samsone356M：三出口 LogitNorm＋第二/三遍独立 LoRA 与循环偏置

本地 Windows 维护源代码，经用户 GitHub 同步到远程 Linux，权重/封存 S2/原音频/GPU 在服务器。本包从 `samsone356m_s2_multipass_option_logitnorm` 复制隔离，原训练、第一阶段标定和旧 checkpoint 合同保留。没有自动安装、联网、stage/commit/push 或提交任务。

## 本次增加的内容

原共享 L14～25 的七个线性投影 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`，第二、第三遍各有独立 LoRA bank：rank8、alpha32、scale4、dropout0。第一遍和共享 Coda 不启用 LoRA。`gate_proj` 是 MLP 投影，原 concat 融合 gate 不加 LoRA。

每个 bank 的 A 独立 Kaiming 随机初始化、B全零；只在安装期间隔离随机数，不改变原训练 RNG。基础 Linear weight/bias 的 Parameter 对象和 state 名保持，基础 LM 仍可训练。LoRA 是额外增量，不改为仅训练适配器。

新增两个独立可训练960维向量 e2/e3，全零初始化，在完整潜状态上逐位置广播，不添加token，不改变位置/RoPE/因果mask。执行顺序：

```text
H0 = L1～13(X)
H1 = Gate(Core_base(H0), H0)
T1 = Coda(H1)
U2 = H1 + e2
H2 = Gate(Core_base+LoRA2(U2), U2)
T2 = Coda(H2)
U3 = H2 + e3
H3 = Gate(Core_base+LoRA3(U3), U3)
T3 = Coda(H3)
```

T1/T2的Coda直接读H1/H2，不读U2/U3。偏置只在第二、第三遍入口各加一次；gate的previous也为该遍带偏置入口U2/U3。加法非原地执行，不能污染保存的出口。三个Coda始终同一完整L26～32/FinalNorm/head，输出不回流Core，所有训练路径保留梯度。

新增LoRA参数3256320、偏置1920，合计 **3258240**。全部使用原gate优化组：max4e-5/min2e-6，同warmup/cosine、AdamW betas .9/.999、eps1e-8、weight_decay .01。原常规参数max1e-5/min1e-6。共享基础参数只进入optimizer一次。

初始B0/e0时与原当前实现三出口输出一致。第一次反向时LoRA A梯度为零符合B0初始化的数学性质；B和偏置有任务梯度，更新后A开始获得梯度。不会将初始A零梯度误判为断图。

## 其余设置保持

- 原发布 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，完整strict恢复，核SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。新实验从原发布权重＋新共享gate W0/b-2及新适配器开始。
- **R=3.5195，tau仅派生1/R=0.28413126864611454**，全程固定。
- 三出口只在首字母用完整34111词表Option-Subspace LogitNorm CE，权重[.07,.29,.64]；仅T3在首字母之后全部答案分隔符/正文/EOS上用原始logits普通token平均CE，beta1。
- 首字母损失除本次update全局实际样本N，正文除全部rank/GA的实际剩余token数U；DDP按world/N、world/U反向，不再除GA。保留原范数分母梯度、均值/非选项、有效slot/gold集合、1e-4小模长原值分支，无附加惩罚。
- 原生teacher forcing、精确 ` answer: `、完整答案+单EOS、500上限/禁止截断。EOS和PAD同token0仍按response/attention mask区分。
- 完整封存S2 `data/Mizar/s2_samsone_paths_filtered_v2`、3epochs、seed1234，逐轮完整无放回、不补样、不丢尾批；数据/音频/索引逻辑原字节复制，不全库预解码或音频内容hash。
- 8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8、FP32/noAMP/noTF32/noScaler/noClip/noGradientCheckpoint/noCache；micro2/GA4/GBS64，ceil5%warmup+cosine，projector dropout .5。
- 训练projector、LM32/FinalNorm、gate及全部新增参数；冻结Whisper并eval、SEP和绑定embedding/head。
- 每题正式70block/3gate/3norm/3head，原始单T3推理56block。若N仍272824则4263更新/轮、总12789、warmup640，服务器复核实际N。

## 本地同步

仓库根 PowerShell：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/sync_files.txt
git diff --cached --stat
git commit -m "Add pass-specific rank8 LoRA and zero step biases to Samsone356M LogitNorm"
git push
```

## 正式提交

可直接提交正式训练，短测是可选项，不是前置要求：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh
```

CPU环境功能检查/原录音映射stat/原生全数据BPE索引/完整权重准入成功后恰好一次vc，失败零提交。节点重新核验；原tmpfs原字节后台复制完整后切换本地读，拥有token匹配才清理。

默认独立输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
samsone356m_s2_logitnorm_lora_r8_a32_stepbias_r3p5195_fp32_3epochs_gbs64_v1/
formal_<tag>/formal/
```

`Submitted once`只表示提交成功。正式完成需`training_report.json.status=PASS`、全3轮覆盖、精确total_steps、冻结值保持及最终模型/AdamW checkpoint重载检查通过。

纯预览（不读生产资产/不加载ML/不提交GPU）及仅CPU准入：

```bash
bash code/RSmol/run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh --check-args
bash code/RSmol/run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh --preflight-only
```

可选独立2更新短测，默认`smoke_<tag>/formal/`，通过为PASS_SMOKE，不自动接正式训练：

```bash
bash code/RSmol/run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh --smoke-updates 2
```

## 保存、恢复和推理

新schema102/独立route/adapter合同绑定rank8/alpha32/两bank/两bias/出口边界和原loss。保留原每半轮保存、最新4份、完整state/AdamW/游标/每rank RNG、恢复前严格合同/数据/source/init/environment/frozen/head tie/参数库存校验。只支持本实验自身正式checkpoint续训，拒绝旧schema101、其他rank/alpha/bias位置或smoke恢复为正式。

```bash
bash code/RSmol/run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh \
  --resume-checkpoint /absolute/path/to/formal_TAG/formal/checkpoints/model--step-N.ckpt
```

自动使用原outer输出目录。恢复时保留学得LoRA/偏置/gate，不重新初始化；日志超恢复点先备份再回退。

`inference.py:load(args, trained_checkpoint, device)`用于新schema严格恢复，不读训练库、不恢复optimizer/RNG到模型。推理保留学得LoRA2/LoRA3、e2/e3和gate，输出原始T3 logits，不应用R缩放。原无cache完整前缀HF输入适配保持；LoRA bank每次block前选择、finally恢复，不合并进共享W，不影响第一遍或Coda。

## 日志与验收

原metrics保持：总loss/三个letter CE/加权letter/text/实际N-U/原模长/LabelMass/准确率/低模长比例/模长比/梯度/LR/最慢rank耗时/吞吐/显存。config_audit额外列lora和step_bias参数数、入口/出口约定；first_gradient_rank另列lora_A/B和step_bias2/3角色，A首步为零是预期。

离线验收入口：

```powershell
python -B tests/validate_samsone356m_logitnorm_lora_r8_stepbias.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

结果与完整历史见`audit_reports/samsone356m_logitnorm_lora_r8_stepbias_validation.json`。真实小native32/34111头/BPE/WAV/Autograd/AdamW和两进程CPU Gloo；小audio/features、封存元数据和vc/conda为明确夹具。新增非零adapter独立稠密W+4BA参考、错误gate残差/错误出口负对照、遍次隔离/异常清理、初始等价/Parameter和RNG保持、首步及后续梯度、完整checkpoint与续训均通过。Windows测试的torchaudio ABI适配/文件rendezvous不进入Linux生产。未加载服务器生产权重/数据或运行CUDA/NCCL，实际显存/吞吐/收敛效果须远程运行确认。

最终完整 **18/18通过、0跳过**，测试主体101.129秒、总验收106.035秒，139份受保护原文件字节不变。完整3轮CPU Gloo包含1样本尾批/空rank、轮内中断后模型与AdamW比较、独立2步短测及新schema原始logits/HF生成恢复；全尺寸GQA投影形状和新增3258240参数核验通过。首轮测试计数误将GQA/MLP当方阵、独立出口检查误将stack反向零梯度当成None，两处测试已修正并保留失败历史；生产源码在这些验收期间未变。当前源码SHA256为 `a2c3e721372d1bbf36281ba7a1b87861e793e2b7f497d2485bc13798a8770a37`。损失、数据、训练器、严格恢复等13份核心文件与母本原字节一致，差异集中在新适配器、循环、参数分组和独立合同/入口。
