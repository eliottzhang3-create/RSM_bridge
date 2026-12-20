# 三个原训练入口：发布权重直接训练 S2，使用 Stage1 学习率

用户已明确要求原地替换三个现有入口。以下三个脚本名称不变，当前均为**完整发布模型初始化 → 新建对应 MeSH routers → 仅训练封存 S2 两轮**。内部各自绑定独立 direct-S2 运行模块；旧两阶段 Python 合同保留作已有 checkpoint 溯源。

| 原入口（code/RSmol 下） | 当前运行模块 | schema / stage | 架构 / 新增参数 | 初始化 |
| --- | --- | --- | --- | --- |
| run_samsone356m_mesh_l14_28x2_4slot_3090.sh | samsone356m_mesh_l14_28x2_4slot_stage2_from_released | 464 / MESH_L2_B4_DIRECT_S2 | 47逻辑层 / 4槽6router / 23064 | B4_SAFER |
| run_samsone356m_mesh_l14_28x2_6slot_3090.sh | samsone356m_mesh_l14_28x2_6slot_stage2_from_released | 465 / MESH_L2_B6_DIRECT_S2 | 47逻辑层 / 6槽6router / 34596 | B6 |
| run_samsone356m_mesh_l14_28x3_6slot_3090.sh | samsone356m_mesh_l14_28x3_6slot_stage2_from_released | 466 / MESH_L3_B6_DIRECT_S2 | 62逻辑层 / 6槽8router / 46128 | L3_B6 |

五槽 direct-S2 训练 schema457 是训练流程参考；用户提供的 `run_samsone356m_mesh_stage2_from_released_eval_3090.sh` 及其 runtime 用于核对发布初始化身份与训练来源合同的区分，原评测代码保持原样。

## 初始化与原架构

默认 `--checkpoint` 为原发布文件：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

绑定 SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，构造前后核 bytes/SHA。完整 strict 继承发布模型的 Whisper/pooler、Projector、SEP、LM32/FinalNorm、绑定 embedding/head，来源 BF16 转 FP32。Projector 和 LM 继承发布学习值，随后仅新增本版 routers；所有 router weight 置零，bias 分别采用当前 `ROUTER_INIT_BIAS_B4_SAFER`、`ROUTER_INIT_BIAS_B6`、`ROUTER_INIT_BIAS_L3_B6`。新 AdamW、scheduler、seed、游标从 step0 开始。

初始化不读取项目 Stage1/Stage2 训练 checkpoint、旧训练数据或旧 staging；不恢复来源 optimizer/moments/scheduler/RNG/游标。--checkpoint 可用于发布文件的挂载别名，内容必须仍为指定发布模型。正常首次提交无需传该参数。

三版均原生32物理层、hidden960/FF2560/15:5GQA/34111绑定词表，Core 固定 **0-based layers[13:28]**。Prelude[0:13]→共享Core15层×2或×3→Coda[28:32]→一次final norm/head。每forward m0为Prelude前完整多模态嵌入，其他槽零，padding置零，全槽加性可写；六槽的自由槽之后可非零。pre query/value使用Prelude输出，循环query为对应Core输入、write value为Core输出。两循环write_0/read_0→write_1/read_final；三循环write_0/read_0→write_1/read_1→write_2/read_final。完整反传，原RoPE位置、无detach/循环缩放/额外norm/LoRA/辅助loss保持。统计维度分别6×6、6×8、8×8（每行S个概率＋熵＋计数）；优化器始终5个具名组。

## S2 数据与 Stage1 学习率

唯一默认训练数据：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2
```

完整封存直接答案及EOS、原问题/选项顺序/gold、原录音映射保持，不重筛/去重/改manifest。CPU metadata/text准入不扫描解码全库音频。原SoundFileFP32→逐声道16k→mono→首30s/右补480000→Whisper50及原SEP/native lowercase-ASCII/prune/精确answer cue保持。动态右padding，8192context/max_tokens=None，完整答案/EOS监督，无500限制或截断。

| 参数类别 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32及final norm | 1e-6 | 5e-5 | 5e-6 |
| 全部routers | 1e-6 | 1e-4 | 1e-5 |

均2epochs、seed1234、严格 **8GPU×micro4×GA4=GBS128**。按实际S2行数N计算steps/epoch=ceil(N/128)、total=2*ceil(N/128)、warmup=ceil(total*5%)；历史N272824时2132/轮、4264总步、214warmup、尾56条（每rank7，micro4+3，实际GA2）。Stage1学习率端点和公式按S2 horizon运行，不使用23086/1155步日程。两轮连续linear warmup+cosine；每轮randperm(seed+epoch)，无放回/补齐/丢尾/跨轮拼尾。

FP32参数/激活/梯度/Adam moments，dropout0/noAMP-TF32-Scaler/noKV-noactivation checkpoint。冻结Whisper/pooler且eval、SEP、绑定embedding/head；Projector/LM32/final norm/routers首步训练。loss保持各rank-local micro有效答案EOS token均值，再平均实际micro与活跃rank。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01、norm/bias/router WD0；GA/DDP后global clip1，非有限在optimizer更新前失败，不自动跳样本、改批次或加归一化。

## 同步与三条正式提交命令

本地PowerShell审阅后自行Git同步：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_direct_s2_variants/sync_files.txt
git diff --cached --stat
git commit -m "Switch three Samsone356M MeSH entries to direct S2 with Stage1 learning rates"
git push
```

远程RSLAM仓库根目录先同步：

```bash
git pull --ff-only
```

四槽两循环（SAFER）：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_3090.sh
```

六槽两循环：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_6slot_3090.sh
```

六槽三循环：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh
```

可先为对应命令追加--check-args预览；应显示direct_S2、skip_project_stage1、s2_samsone_paths_filtered_v2、原发布checkpoint和对应router_init。--preflight-only仅CPU准入且零GPU提交。无需Stage1 checkpoint，首次不传resume；不覆盖已有run目录。默认新输出`outputs/RSmol/<各自*_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1>/formal_<timestamp>/formal`。输出/log/index_cache分开；CPU与节点的代码摘要绑定实际原入口及当前私有运行模块，避免预览/准入/执行错配。

仍pdgpu-3090/8GPU64CPU256G/1node/原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1、mellow_c8204d8、Transformers4.54.1。CPU成功后一次vc submit，失败零提交。节点最长S2样本actualmicro4/GA4两临时更新覆盖Adam moments后精确恢复模型/RNG；正式仍从0开始。raw staging使用各自`/dev/shm/samsone356m_mesh_direct_s2_l2_b4_`、`l2_b6_`、`l3_b6_`私有前缀及owner-token，两轮共一份，optimizer边界切换，退出先回收线程后清理。

## 完整恢复与历史入口变化

--resume-checkpoint只用于**本direct-S2版本自身**最新完整未完成快照，保持原outer output、发布来源、数据/代码/环境及配方。完整恢复模型（含已学routers）、五组Adam moments、scheduler/next LR、游标、各rank Python/NumPy/CPU/CUDA RNG；加载后不重新清零已学routers。三版互拒，并拒绝schema457五槽、旧Stage1、旧两阶段Stage2来源。示例：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_3090.sh \
  --resume-checkpoint "/ABSOLUTE/THIS_DIRECT_S2_OUTER/formal/checkpoints/model--step-STEP.ckpt"
```

正常恢复仍默认原发布模型用于构造及冻结参照，不将Stage1文件放入--checkpoint。每1000和warmup/轮边界/末步保存、三关键点和最近两普通保留、冻结检查、两轮精确覆盖/2N曝光、最终完整快照重读及TRAINING_PASS保持。

旧三个Stage1包和对应_stage2包的Python合同/模型代码保留作来源溯源，旧两阶段Stage2入口仍是其原语义；当前这三条公用入口已不承担Stage1训练或旧run恢复。历史验证报告中的原入口SHA对应切换前版本，本次以新direct_variants验证入口/报告为准。用户已授权的三入口与五份说明文档变化单独记录于authorized_changes_before.json及总delivery，其余来源逐字节保护。

## 离线验证边界

`tests/validate_samsone356m_mesh_direct_variants.py --variant l2_b4/l2_b6/l3_b6`逐版验证；`--test test_samsone356m_mesh_direct_variants`做三版交叉检查。覆盖发布BF16完整加载至FP32/参数对象保持、精确fresh routers、新optimizer空、初始化与旧各架构前向梯度逐值相同、源SHA竞争/坏张量拒绝、独立槽公式/全梯度/native因果标签/生产960meta、真实WAV/封存S2/>500与8192边界、所有4264更新LR-WD与五槽参考相同、双进程Gloo不等目标/空rank、33行两轮micro4GA4及轮内轮边界模型/Adam/RNG恢复、staging/原入口预览/CPU失败零submit/一次8GPU mock submit/失败清理。

tiny发布tensor文件、encoder/features、合成完成元数据、conda/vc为明确夹具；未读远程生产权重/全库真实音频或运行CUDA/NCCL，不能据此认定真实训练稳定。既有Windows离线TorchAudio扩展适配仅在测试启动器，正式Linux后端保持。验证及交付报告在`audit_reports/samsone356m_mesh_direct_*`，完整同步清单在本目录sync_files.txt。

最终当前版本：三版各 **19/19**、交叉 **7/7**，共 **64项通过、0 skip**。最后将母本探针的旧“v4”说明统一为“S2”后，三版完整重跑与交叉复核均通过。除用户授权的三入口、五份说明及RM前插之外，**819份既有来源**原字节保持；旧五槽 direct-S2 和所引用评测实现均未改。
