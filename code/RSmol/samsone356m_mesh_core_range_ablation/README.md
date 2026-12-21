# Samsone356M MeSH 循环范围消融：三份隔离的 direct-S2 训练

从 schema457 原实现逐版复制，只调整循环范围。已有 L14–28 不修改。
完整配置、恢复和单版验证命令见各训练包 README。

| 版本 | Prelude | 共享 Core，两遍 | Coda | 物理层 / 逻辑调用 | schema |
| --- | --- | --- | --- | --- | --- |
| [L10–24](../samsone356m_mesh_l10_24x2_stage2_from_released/README.md) | L1–9 | L10–24 | L25–32 | 32 / 47 | 481 |
| [L10–28](../samsone356m_mesh_l10_28x2_stage2_from_released/README.md) | L1–9 | L10–28 | L29–32 | 32 / 51 | 482 |
| [L14–24](../samsone356m_mesh_l14_24x2_stage2_from_released/README.md) | L1–13 | L14–24 | L25–32 | 32 / 43 | 483 |
| 已有 L14–28 | L1–13 | L14–28 | L29–32 | 32 / 47 | 457 |

表内层号从 1 开始，端点均包含。每次循环复用同一组物理层和 Parameter；各版保留全部原32层，最终 Norm/head 只执行一次。
五槽/六router/28830新增参数不变。Prelude query/value=Prelude输出，Core query=该轮输入、write value=该轮输出，最终 read 后进入 Coda。所有槽加性可写，每forward重新构造memory。
六router权重全零、bias与原457逐项相同；read_final保持原softmax(W*x2+b)。本次不添加前一任务的U/RMSNorm输出项，也不使用前一任务的独立read_final学习率或项目Stage1 checkpoint。

## 三版完全相同的训练条件

默认完整发布权重：
`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`
，SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
strict继承原完整模型，转FP32，再加入fresh原版routers；新建Adam、schedule、RNG与step0。
仅训练封存 `data/Mizar/s2_samsone_paths_filtered_v2`，无需重跑Stage1或准备S2。

2epochs/seed1234，8GPU × microbatch4 × GA4 = GBS128。每轮完整randperm、保留尾批、不补齐、不跨轮拼尾。
动态 `total_steps=2*ceil(N/128)`，5%linear warmup+cosine；历史N272824对应4264步、214 warmup。
学习率数值与参考457一致（沿用其Stage1 LR，训练数据仍只有S2）：

| 参数 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| 全32层 LM / FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| 全六routers，包括read_final | 1e-6 | 1e-4 | 1e-5 |

原五具名AdamW组、micro均值CE/活跃rank均值、globalclip1保持。
冻结Whisper/pooler eval、SEP、绑定embedding/head；Projector/全LM32/FinalNorm/routers训练。
FP32/dropout0/noAMP-TF32-Scaler/noKV-noactivation checkpoint。
原录音和直接答案、原native音频/文本预处理、answer+EOS监督、context8192/no500/no截断均保留。
三版动态步数、数据顺序和LR相同，但43/47/51调用并非等FLOPs实验；显存、速度及效果需远程测量。

## GitHub同步与三个提交命令

本地Windows只管理代码，权重/数据和训练在远程Linux。以下Git命令交由用户审阅执行，本轮未自动暂存、提交或推送。
`sync_files.txt`列出三版、原依赖、测试/验证报告和文档，避免将其他并行工作的改动一起暂存。

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_core_range_ablation/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M MeSH core range S2 ablations"
git push
```

远程仓库根执行，三条命令各提交一个8卡训练任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l10_24x2_stage2_from_released_3090.sh
bash code/RSmol/run_samsone356m_mesh_l10_28x2_stage2_from_released_3090.sh
bash code/RSmol/run_samsone356m_mesh_l14_24x2_stage2_from_released_3090.sh
```

可先给每条入口加 `--check-args` 做零资产预览；`--preflight-only`完整CPU准入且不提交GPU。正常入口先核发布模型和S2 metadata/text，成功后一次vc。
默认 `pdgpu-3090 / 8GPU / 64CPU / 256G / 单节点`，原镜像、`mellow_c8204d8`、Transformers4.54.1。
每个任务各需8卡；上述命令可排队，不保证三个任务同时获得资源。

## 输出与恢复隔离

每版route前缀为对应包名，完整route=`<package>_5slot_fp32_2epochs_gbs128_s1lr_v1`。
独立 `outputs/RSmol/<route>/formal_<timestamp>/formal/`、log、index_cache、job名和私有 `/dev/shm/samsone356m_mesh_core_<range>_s2_<token>`。
shared-first后台raw staging、全部完成后optimizer边界同步切换、退出owner校验和先回收线程再清理保持。
历史N最终checkpoint在上述formal下 `checkpoints/model--step-4264.ckpt`；实际总步数以本次数据准入geometry为准。

首次提交不传resume。恢复使用同版wrapper的 `--resume-checkpoint` 指向该版原outer中最新未完成的完整断点。
保存并恢复完整模型/已学router、五组Adam moments/nextLR、游标和各rank RNG；schema/route/stage/范围recipe/代码/数据/环境合同一致才允许恢复。
即使三版模型state键与shape相同，也拒绝跨范围、旧457、Stage1/旧Stage2或输出条件化469断点。
最长micro4/GA4两次临时更新探针还原后才正式step0，不自动降batch或改精度。完成须核实际2N覆盖、冻结保持、完整checkpoint重读及training_report PASS/TRAINING_PASS。
现有eval入口未注册481/482/483，本轮交付训练实现。

## 验证与审计

按L10–24→L10–28→L14–24逐版创建并完整验证，上一版全部通过才创建下一版。
单版入口为 `tests/validate_samsone356m_mesh_core_range.py --variant <l10_24|l10_28|l14_24>`，三份报告位于 `audit_reports/samsone356m_mesh_core_range_<range>_validation.json`。
跨版检查和最终交付检查：

```powershell
python -B tests/validate_samsone356m_mesh_core_range_cross.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_mesh_core_range_delivery.py
```

使用已有离线依赖，真实tiny32 Transformer/完整tokenizer/真实WAV/双Gloo；独立五槽方程与全梯度、eager/SDPA实际调用顺序/共享参数/一次Norm-head、发布完整状态继承、全4264 LR与数据采样、micro均值目标、空rank尾批、33条两轮完整trainer与轮内/轮边界Adam-RNG恢复、staging owner及实际Bash入口均有本地验证。
跨版比较相同初始模型和router张量、优化器库存、完整LR、公共recipe，并拒绝相同shape的跨范围恢复。`parent_sources.json`保护426份已有实现，`rm_before.json`核验本次前插完整保留原RM正文。
最终报告须匹配当前源码与代码身份；具体条数/耗时以报告为准。
发布构造/tiny encoder-features/conda-vc是明确夹具；未读取远程生产权重/全库音频，未执行CUDA/NCCL、真实vc或训练准确率测量。本地PASS仅代表所列本地验证。
