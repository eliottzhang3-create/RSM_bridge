# Samsone356M：三出口 Option-Subspace LogitNorm 正式训练

本地 Windows 只维护源代码，经用户 GitHub 同步到远程 Linux；权重、封存 S2 数据、原音频和 GPU 均在服务器。本包复制隔离原 `samsone356m_s2_l14_25x3_concat_gate`，保留该母本和第一阶段标定包。没有自动安装、联网、stage/commit/push 或提交任务。

## 固定实验

- 原始发布权重：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。首次从头训练拒绝项目训练 checkpoint；完整权重 SHA 必须等于标定所用发布权重 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
- 全新共享 concat gate：W=0、bias=-2；三遍均融合全部序列位置。三遍共享原 L14～25；32 个物理层及绑定 embedding/head 保留。
- **R=3.5195 为唯一配置源，tau=1/R=0.28413126864611454**，全程固定。R 为用户确认的 1.5M 上界四位小数舍入值，不再自动标定或调整。标定 M=2.3463201714220467、Q75=3.166687833329156、n1000/seed1234仅作溯源，不作为正式训练样本范围。
- 完整封存 S2：`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`；每轮全量无放回排列，无补样/丢尾批/截断。只核 metadata、原录音映射和 stat，不全库预解码或计算音频内容 hash。
- 8×3090、64 CPU、256G、1node，原镜像和 `mellow_c8204d8`，单节点 DDP。3 epochs、seed1234、micro2、GA4、GBS64。FP32、无 AMP/TF32/GradScaler/梯度裁剪/梯度检查点/cache；projector 原 dropout .5。
- 训练 projector、全部 LM 层/FinalNorm 和 gate；冻结 Whisper 并保持 eval、SEP、绑定 embedding/lm_head。
- 原 AdamW betas .9/.999、eps1e-8、weight_decay .01；常规组 max1e-5/min1e-6，gate max4e-5/min2e-6；5%向上取整 warmup，随后 cosine，首更新用 min，最后实际更新用 min。

若封存数据仍272824条：每轮4263更新，共12789，warmup640，尾批56；服务器重新核验 N 后计算。每半轮 checkpoint（该 N 下2132/4263/6395/8526/10658/12789），保留最新4个完整文件，原子保存完整模型/AdamW/调度游标/每rank RNG。

## 前向与两项损失

原 SoundFile FP32→各声道16k→mono→首30秒或补480000→Whisper50→projector，每个微批仅一次音频前端和 projector。原生题面和精确 ` answer: `、原完整答案加单EOS，最大完整序列500；保留 teacher forcing 和因果 mask。

```text
L1～13 → [共享L14～25 → 共享gate] × 3 → H1/H2/H3
每个完整H_t → 同一完整L26～32 → 同一FinalNorm → 同一lm_head
```

49共享+21 Coda=70次正式block，3gate/3norm；Coda不回流后续Core，所有训练路径保留梯度。T1/T2 head只算首字母预测行，T3 head算首字母及剩余有效监督行，避免题面/padding产生完整词表矩阵；隐藏状态仍经过完整Coda。

```text
L_letter = sum_samples(0.07 CE_LN_T1 + 0.29 CE_LN_T2 + 0.64 CE_LN_T3) / N_actual
L_text   = sum_T3_remaining_tokens(CE_raw) / U_actual
L_total  = L_letter + 1.0 L_text
```

N/U覆盖本次optimizer update的全部rank和全部梯度累积微批，尾批用实际数。DDP局部反向按 world_size/N 和 world_size/U缩放，抵消DDP的rank平均，不额外除GA，不使用微批均值的均值。

首字母：仅有效原槽字母logits去均值，r>1e-4时可微归一化到R，否则原值保留。分母不detach；小模长分支避免除零及sqrt(0)反向NaN。可微scatter只回填真实选项位置，保持选项均值和其他34111-K logits；完整词表log_softmax上的gold集合logsumexp取负。保留均值不保证Label Mass数值不变，完整词表监督仍在。

正文：仅T3**原始logits**上首字母之后全部原答案token，包括 `)`、空白等实际BPE分隔符、正文及EOS；首字母不重复进入正文项。按原response/attention掩码识别EOS和padding，两者虽然都为token0，EOS必须保留。标签位a用logits位a-1预测；不允许未来答案泄漏。

当前封存S2为四个非空选项；索引核原首字母token和完整原生prefix不变。loss内核支持变长有效K/空槽mask/多gold；gold按原正文大小写/空白等价，不因ASCII清洗碰撞合并不同正文。固定R的四选一唯一gold条件CE理论下界约0.05025776，最大条件置信度95.0984%；全词表CE还含Label Mass项，不以旧普通CE的0.01作新首字母loss通过门槛。

## 本地同步

仓库根 PowerShell：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_multipass_option_logitnorm/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M multi-pass option LogitNorm training at R3.5195"
git push
```

## 远程预览与独立短测

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh --check-args
```

纯Bash参数预览，不读生产资产/加载ML/提交GPU。只做CPU模型、数据与索引准入：

```bash
bash code/RSmol/run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh --preflight-only
```

推荐先独立提交2个实际optimizer updates，检查真实GPU显存、梯度、性能和checkpoint恢复校验：

```bash
bash code/RSmol/run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh --smoke-updates 2
```

短测仍使用完整正式架构、数据和LR调度，默认独立 `smoke_<tag>/formal/`。通过需 `training_report.json.status=PASS_SMOKE`、steps2，完整冻结值/模型/AdamW保存校验通过；不代表三轮训练完成。短测checkpoint不能作为正式初始化或正式恢复，不能与resume合用。短测后用户查看报告，再另行提交正式任务；入口不会自动串联两个作业。

## 正式提交

```bash
bash code/RSmol/run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh
```

CPU完整准入成功后才恰好一次vc，失败零提交。默认新输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/
formal_<tag>/formal/
```

`Submitted once`只表示提交成功。正式完成需 `training_report.json.status=PASS`、3epochs、完整数据覆盖、optimizer_steps等于重新核验出的total_steps，并通过最终checkpoint重载逐值检查。

恢复本实验自己的最新完整checkpoint：

```bash
bash code/RSmol/run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh \
  --resume-checkpoint /absolute/path/to/formal_TAG/formal/checkpoints/model--step-N.ckpt
```

自动使用原outer输出目录，不重置gate/R/optimizer/RNG/学习率。schema101、route、loss合同、源码、数据/索引、初始化、环境、参数库存、冻结值、绑定head与游标严格一致；拒绝旧单出口训练、不同R、错输出或已有更新checkpoint。日志超出恢复点部分先备份再回退；不静默跳过坏完整行。

原作业内raw-byte复制到拥有token标记的tmpfs，全部复制完成后切换本地读取；共享盘阶段仍原路径读取，空间不足或复制错误明确失败。不预解码整个音频库，不安装依赖。脚本仅清理由本作业所有权标记匹配的tmpfs目录。

## 日志与推理

- `metrics.jsonl`：总loss、三出口首字母LN CE、加权letter_loss、text_loss、实际N/U、两组LR/梯度范数、原始模长/均值/Label Mass/准确率/低模长比例、原始跨遍模长比。
- 同一日志还记录最慢rank每次更新用时、实际样本/正文token吞吐与全部rank峰值CUDA allocated显存的最大值，供远程短测检查。
- `config_audit.json`、`first_gradient_rank*.json`：原生来源首字母/正文/EOS边界、三出口prefix因果检查、参数训练性/冻结摘要。
- `checkpoints/`和`training_report.json`：完整恢复文件和最终结果；`failure_rank*.json`记录失败原因。

`inference.py:load(args, trained_checkpoint, device)`是本新schema的严格只读恢复入口；args为原发布权重及本地配置路径，不读取训练库。不恢复optimizer/RNG到模型；恢复后的普通前向只跑原56block T3，原始logits，无R缩放，cache关闭；HF原生无cache生成可用。loss中的归一化函数不会进入该推理路径。现有旧评测脚本若只接受旧schema，不直接将新checkpoint强塞旧入口。

HF4.54对inputs_embeds自动启用cache，因此恢复入口只对本实例采用`raw_generation.py`的输入准备方法，拼接原多模态前缀与已生成token并完整重算；不改层计算、参数、词表评分或停止规则。实际HF greedy生成与独立逐步原56block重算逐token相同的验收通过。

原始模长比趋近1与净纠错改善属于训练后观测结果。径向梯度检查仅针对首字母LogitNorm分量；正文梯度、共享参数与AdamW仍可改变原始模长。

## 验证边界

只用已有本地CPU依赖：

```powershell
python -B tests/validate_samsone356m_multipass_option_logitnorm.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

结果与历史见 `audit_reports/samsone356m_multipass_option_logitnorm_validation.json`。真实小native32 Llama/34111头/BPE、SoundFile WAV、Autograd、AdamW和CPU Gloo；小audio encoder/features、元数据/调度接口均为明确夹具。Windows测试仅使用torchaudio ABI适配和文件rendezvous，不进入Linux生产。未加载远程生产权重/训练库或运行CUDA/NCCL，不宣称实际3090显存、吞吐或最终收敛效果已经验证。

最终完整 **11/11通过、0跳过**，主体92.361秒、总验证98.459秒，108份受保护原文件原字节保持。覆盖真实eager/SDPA三出口与独立原recurrent/七层Coda、70block/3gate/3norm/3head、共享Coda梯度累加及所有32层/projector/gate/FinalNorm梯度、EOS/pad及多gold、固定半径/零与阈值分支/径向梯度、两进程Gloo不同微批和token数的独立手算梯度、尾批1样本/空rank、3轮完整训练与轮内中断续训模型/AdamW比较、独立2步smoke、严格schema恢复和原始logits/HF生成。源码SHA256为 `618cb2f34c4a4fb4e2dd391166672fdb2729f5d0c83a4f004007f489e703f2c2`。首次Windows libuv启动失败及HF自动cache边界失败均保留在验证历史，修复后完整通过，未跳过或放宽正式校验。
