# Samsone356M：L14–25 两遍、双出口选项正交梯度监督

从 `run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh` 及其包完整复制隔离。原三出口固定半径版本保持原样；本版 schema104、独立 route/output/index/log，不依赖半径标定报告。

## 训练配置

- 从原发布 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` 全量 strict 加载；SHA256 为 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
- 完整 sealed S2，3 epochs，seed1234；8×3090 / 64CPU / 256G / 1node，原镜像及 `mellow_c8204d8`。
- microbatch2 × GA4 × 8 = GBS64，尾批按实际样本数；若 N=272824，4263步/轮、12789总步、640步warmup、尾批56。
- FP32；关闭 AMP、TF32、GradScaler、cache、activation checkpointing；不启用梯度裁剪。
- 训练 Projector、完整 LM32/各Norm/FinalNorm、共享Gate；冻结并eval音频encoder，冻结SEP及原绑定embedding/lm_head。没有LoRA、循环偏置或delta reentry。
- AdamW betas(.9,.999)、eps1e-8、WD.01；Gate LR max4e-5/min2e-6，其余max1e-5/min1e-6；ceil5%warmup+cosine。原dropout、完整音频和500token上限保持，禁止截断。

## 两遍共享前向

```text
H0 = Front_L1:13(native_multimodal_sequence)
for t = 1, 2:
    C_t = Core_L14:25(H_{t-1})
    G_t = sigmoid(Linear_shared(cat(C_t, H_{t-1})))
    H_t = G_t*C_t + (1-G_t)*H_{t-1}
    T_t = lm_head(FinalNorm(Coda_L26:32(H_t)))
```

同一Core/Gate/Coda/FinalNorm/head共享参数；Gate W0/b−2，两遍都融合完整序列。Coda不回流下次Core，循环和两个出口均完整反向，无pass数量除法。训练51次block、2Gate、2FinalNorm、2head；仅T2推理44次block、2Gate、1FinalNorm。

T1的head只计算每题首字母目标a的预测行a−1；T2的head只计算首字母及后续有效答案的预测行。完整隐藏状态仍走完整Coda，prompt和padding不会产生训练词表矩阵。

## 损失

仅首字母预测行从完整34111维原始logits提取有效选项，按当前有效K去均值。对于中心化向量x：

```python
norm = x.norm(dim=-1, keepdim=True)
x_tilde = torch.where(
    norm > 1e-4,
    norm.detach() * (x / norm.clamp(min=1e-6)),
    x,
)
```

只detach分子；分母保留梯度。加回可微均值后，可微scatter仅写真实选项槽位；全部非选项logits不变。完整词表log_softmax后对gold集合logsumexp取负，支持有效空槽掩码和多个等价正确正文槽；保留原生大小写/空白等价规则，不能按ASCII清洗误合并。

正常分支前向等于原始logits（FP32舍入误差范围内），因此前向CE和Label Mass也等价。反向为 I−xxᵀ/r²：径向0、切向1×，选项均值方向和非选项直接梯度保留。低范数分支是恒等梯度。没有固定R或tau，没有固定半径CE下界，没有附加惩罚项。

```text
L_letter = sum_samples(0.20 CE_T1 + 0.80 CE_T2) / N_global
L_text   = sum_T2_raw_remaining_token_CE / max(M_global, 1)
L_total  = L_letter + 1.0 L_text
```

N和M分别覆盖一次optimizer update的所有rank、所有GA微批的实际样本/正文token总数。局部反向使用world/N和world/max(M,1)抵消DDP平均，不额外除GA、不平均微批均值。空rank/dummy零贡献，M=0时正文贡献0。

正文只由最终T2原始logits监督，包括首字母后的分隔符、选项正文和EOS，首字母不重复计入正文。按response/attention位置保留EOS，不能因EOS/PAD同为token0而误删。原生答案仍要求首字母加至少EOS；M=0保护不放宽数据合法性检查。

注意：该自定义反向不保证原始模长或T2/T1比值不增长，正文、共享上游参数和AdamW仍可改变模长。K=2时中心化空间一维，去除径向梯度也会去掉全部选项区分梯度；当前sealed S2严格四个有效选项。若以后扩到二选一，需要另行决定目标，不静默改公式。

## 本地提交与远程正式训练

仓库根PowerShell：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_twopass_option_orthograd/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated two-pass Samsone356M option orthogonal-gradient training"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_twopass_option_orthograd_8gpu_3090.sh
```

可直接正式提交，不要求先执行短测。入口仍会先在CPU完成已有环境、sealed S2/原生BPE索引和原始模型的准入，通过后恰好一次vc提交8卡任务；CPU失败零提交。不安装或下载依赖。

可选的纯Bash预览、CPU准入或独立短测（按需分别执行）：

```bash
bash code/RSmol/run_samsone356m_twopass_option_orthograd_8gpu_3090.sh --check-args
bash code/RSmol/run_samsone356m_twopass_option_orthograd_8gpu_3090.sh --preflight-only
bash code/RSmol/run_samsone356m_twopass_option_orthograd_8gpu_3090.sh --smoke-updates 2
```

默认独立输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1/
formal_<tag>/formal/
```

`--output-dir`指定外层目录。smoke另起`smoke_<tag>/formal`，不自动启动正式任务，其checkpoint不能作为正式初始化或正式恢复。

恢复本版最新完整且尚未完成的正式checkpoint：

```bash
bash code/RSmol/run_samsone356m_twopass_option_orthograd_8gpu_3090.sh \
  --resume-checkpoint /absolute/path/to/formal_TAG/formal/checkpoints/model--step-N.ckpt
```

自动使用原outer目录，完整恢复模型、具名AdamW及moments、两组LR游标、每rank RNG、数据顺序。schema104、route、完整recipe/loss/code/data/index/init/environment/frozen/tie/inventory均须一致；拒绝旧三出口/固定半径/其他实验checkpoint。原子保存、每半轮保存及保留最新4份、日志超恢复点先备份再回退保持。

音频原字节在原作业内后台复制到tmpfs，完成后再切换本地读取；不做全库解码审计，只清理本作业owner token匹配的目录。

## 日志和推理

`metrics.jsonl`含两个出口的首字母CE、加权letter_loss、text_loss、总loss、实际N/M、T1/T2原始模长/均值/Label Mass/准确率/小模长比例、T2/T1模长比、两组LR、梯度范数、最慢rank耗时、实际吞吐和max-rank峰值allocated显存。没有第三出口字段。

`config_audit.json`/`first_gradient_rank*.json`记录完整边界因果和梯度检查；正式结束以`training_report.json.status=PASS`、3epochs/完整覆盖/精确total_steps及最终checkpoint逐值重载通过为准。`Submitted once`仅表示已提交。

`inference.py:load(args, trained_checkpoint, device)`提供本schema严格恢复，不读取训练库。普通前向只输出原始T2 logits，不调用训练投影、不平均出口。cache关闭；HF inputs_embeds使用本实例raw_generation适配，完整重算44block，保留原生生成评分与停止规则。旧评测入口若不支持schema104需另行适配，不能直接套旧加载器。

## 本地验证

```powershell
python -B tests/validate_samsone356m_twopass_option_orthograd.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

结果记录在`audit_reports/samsone356m_twopass_option_orthograd_validation.json`。验证前向恒等、解析VJP（不能用普通有限差分验证停梯度）、径向/切向/均值/非选项梯度、零和阈值分支、完整gold集合、native32双出口/独立原生分段参考、监督位置/EOS、真实Gloo全局归约及训练/中断恢复、严格checkpoint和原始推理、实际Bash资源/失败零提交等。

本地是CPU小native模型/完整34111头/BPE/WAV及明确的小音频/生产资产接口夹具，不代表远程生产权重、CUDA/NCCL或3090显存吞吐与收敛已验证。原训练与后续LoRA/delta实验受独立文件摘要保护。

最终完整离线 CPU **12/12通过、0跳过**，测试主体84.060秒、含加载总验收88.868秒；212份受保护文件原字节保持。连续训练与轮内中断恢复后的全部模型、AdamW、具名参数库存、scheduler/cursor和各rank RNG逐值完全一致（atol=rtol=0）。源码SHA256：`d735aba292f1a448595fd777658b9cb2a9ab5c1b6fc96994586d9b0da1cd8ad5`。验收历史保留一次测试旧错误文案不匹配的失败，更新该测试断言后完整通过；生产数学实现未因此改变。
