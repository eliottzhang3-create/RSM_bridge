# Samsone356M 发布权重直接 S2：原生32层与纯双循环

本交付增加两条隔离训练路线，匹配现有schema457五槽MeSH direct-S2的共有配方。
参考评测入口是`run_samsone356m_mesh_stage2_from_released_eval_3090.sh`，训练母本为`samsone356m_mesh_l14_28x2_stage2_from_released`。
本地Windows修改核心代码，用户GitHub同步，远程Linux保存权重、数据和运行GPU。

| 版本 | 包 / 提交脚本中的名称 | schema / stage | 文本层执行 |
| --- | --- | --- | --- |
| 原生baseline | `samsone356m_nonloop_stage2_from_released` | 467 / NONLOOP_STAGE2_FROM_RELEASED | L1→…→L32，32次 |
| 纯双循环 | `samsone356m_loop_l14_28x2_stage2_from_released` | 468 / LOOP_STAGE2_FROM_RELEASED | L1–13→L14–28→L14–28→L29–32，47次 |
| 既有MeSH参照 | `samsone356m_mesh_l14_28x2_stage2_from_released` | 457 / MESH_STAGE2_FROM_RELEASED | 47次，五槽/六routers |

两个新版本均32个独立物理层，零新增参数、零routers、零memory槽。纯循环两遍共享同15层参数，第一遍L28完整输出直接进入第二遍L14，保持完整反传；循环边界无额外Norm/gate/LoRA/残差重注入，末尾一次FinalNorm/head。原生baseline保留原LlamaModel和单遍forward。

两个新checkpoint模型tensor键与形状相同，仍必须核route/schema/stage/完整recipe与来源，不能仅按tensor形状或步数互换。旧schema455 baseline来自项目Stage1且LR较低，不属于本次初始化对照；旧schema457评测器尚不接收这两个新schema。

## 同步后提交

本地仓库根审阅完整清单后，由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_direct_s2_ablation/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M native and pure-loop direct S2 controls"
git push
```

远程仓库根同步：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
```

原生32层baseline：

```bash
bash code/RSmol/run_samsone356m_nonloop_stage2_from_released_3090.sh --check-args
bash code/RSmol/run_samsone356m_nonloop_stage2_from_released_3090.sh
```

无MeSH纯双循环：

```bash
bash code/RSmol/run_samsone356m_loop_l14_28x2_stage2_from_released_3090.sh --check-args
bash code/RSmol/run_samsone356m_loop_l14_28x2_stage2_from_released_3090.sh
```

每条正式命令单独提交一个pdgpu-3090作业，8GPU/64CPU/256G/1node、原镜像、mellow_c8204d8/Transformers4.54.1。
无需Stage1或重新准备S2，首次不传resume。`--check-args`不读资产，`--preflight-only`只做CPU准入、零vc。
路径、workers、host-memory与queue可显式覆盖；batch/epochs/精度固定。

## 两者共同配方

- 初始化：同完整发布`models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，strict加载并转FP32，不访问项目Stage1 checkpoint/训练数据。
- 数据：封存`data/Mizar/s2_samsone_paths_filtered_v2`全部原录音、直接答案和题选顺序；同native frontend、tokenizer/prune、52位置音频SEP前缀、答案EOS监督、动态右padding/context8192/禁止截断。
- 预算：2epochs、seed1234、8×micro4×GA4=GBS128；逐轮randperm，无重复补齐、丢尾或跨轮拼尾。total=2×ceil(N/128)，warmup=ceil(total×5%)。历史N272824对应4264步、214warmup、545648曝光。
- 学习率：Projector `1e-6→3e-5→3e-6`，LM32/FinalNorm `1e-6→5e-5→5e-6`，5%linear warmup+cosine跨两轮连续，与schema457共有参数每次实际更新一致。
- 优化：四具名AdamW组，betas(.9,.999)/eps1e-8、矩阵WD.01和Norm/biasWD0；micro有效目标token均值再平均实际micro/活跃rank，GA/DDP后globalclip1，非有限失败。
- 冻结与精度：Whisper/pooler eval、SEP、绑定embedding/head冻结；Projector/32物理层/FinalNorm首步训练。FP32/dropout0/noAMP-noTF32-noScaler/noKV/noactivation checkpoint。
- 生命周期：CPU只核metadata/text；shared-first后台raw staging，两轮私有tmpfs、完整后optimizer边界全rank切换，owner/token与32GiB余量检查；作业内最长micro4/GA4两临时更新后还原模型/RNG。

这是相同数据曝光和更新预算的比较，32次与47次层执行的计算成本分别记录。

## 输出和恢复

两个outer输出分别为：

```text
outputs/RSmol/samsone356m_nonloop_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_<timestamp>/
outputs/RSmol/samsone356m_loop_l14_28x2_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_<timestamp>/
```

实际训练在其`formal/`，历史N对应最终`formal/checkpoints/model--step-4264.ckpt`。
两者checkpoint均保留完整模型、四组具名Adam/moments/nextLR、数据游标、每rank RNG及来源/数据/代码/环境合同。
每1000和warmup/轮边界/末步保存，保留三个关键点与最近两普通。full-resume只接受自身原outer最新未完成断点：

```bash
bash code/RSmol/run_samsone356m_nonloop_stage2_from_released_3090.sh \
  --resume-checkpoint /absolute/native_outer/formal/checkpoints/model--step-STEP.ckpt
bash code/RSmol/run_samsone356m_loop_l14_28x2_stage2_from_released_3090.sh \
  --resume-checkpoint /absolute/loop_outer/formal/checkpoints/model--step-STEP.ckpt
```

## 本地验收和证据边界

```powershell
python -B tests/validate_samsone356m_direct_s2_ablation.py --variant native --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_direct_s2_ablation.py --variant loop --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_direct_s2_delivery.py
```

状态以`audit_reports/samsone356m_direct_s2_{native,loop}_validation.json`及`..._delivery.json`为准。
`parent_sources.json`保护修改前447份旧来源（normalized LF），`sync_files.txt`列实际同步文件；不覆盖用户其他实验改动。
检查使用真实小宽32层Transformer/完整tokenizer/真实WAV/封存S2/本地Gloo；发布构造、小encoder/features和conda/vc明确为夹具。
本次只交付训练及提交命令。未访问远程生产权重或执行CUDA/NCCL/远程vc，显存、吞吐、稳定性、收敛和正式评分仍需服务器证据。

最终当前版本：原生baseline **17/17**、纯循环 **18/18**，合计 **35项通过、0跳过**。独立eager/SDPA双循环方程与全部梯度、L28→L14直通、一次FinalNorm、共有参数全日程LR/WD与S2窗口对齐、真实Gloo尾批/完整恢复通过。最终交付检查另核447旧来源、482同步路径及纯参数预览。旧Stage1合同的无用code-identity依赖已移除；baseline与纯循环同样限定Transformers4.54.1；上述调整后两套完整重跑通过。
