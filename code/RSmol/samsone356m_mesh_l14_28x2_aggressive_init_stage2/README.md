# Samsone356M 激进初始化来源 MeSH Stage2：封存S2训练两轮

复制隔离现有 `samsone356m_mesh_l14_28x2_stage2`。架构、S2 reader、优化器、损失、采样和训练主体保持一致，改为继承激进初始化版 Stage1 最终checkpoint，并使用独立schema456/route/stage、日志、索引缓存和私有staging目录。本地Windows维护核心代码，用户经GitHub同步至远程Linux；本地不包含生产权重和数据。

## 来源与继承

默认 `--checkpoint`：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_aggressive_init_5slot_fp32_2epochs_gbs128_v1/formal_20261218_165837472741418/formal/checkpoints/model--step-23086.ckpt
```

严格核验激进版schema453/对应route/MESH、step23086/cursor[2,0]/2epochs、来源原recipe/1477384行geometry/context8192、发布初始化身份、合同checksum及完成scheduler元数据。完整state键/shape/FP32有限值、冻结checksum/逐值冻结参照、绑定embedding/head别名和五组具名库存均校验。

**Projector、LM32层、FinalNorm、六个router的weight与bias全部继承训练后的值。** 激进初始化是来源Stage1的历史起点，S2不会把router重置为零weight或重新施加初始bias。构造器中的临时初始值会在正式训练前被来源完整state严格覆盖并逐值重核。

发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 作为 `--base-checkpoint`，仅用于模型构造及冻结参数参照，SHA256为 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。不读取旧Stage1 manifest/staging，不安装来源optimizer/moments/scheduler/RNG/游标。S2从新step0、新AdamW/schedule及seed开始；完整torch.load载荷仍有I/O成本。

## 架构与训练配方

原生32×960、FF2560、15:5 GQA、34111裁剪绑定词表。`layers[0:13] → layers[13:28] ×2共享 → layers[28:32] → FinalNorm/head一次`，32物理层/47次执行。五槽每forward重建，m0为Prelude前完整多模态embedding，其他槽零，五槽加性可写。pre query/value为Prelude输出；loop query为对应Core输入、write value为对应Core输出；第二次写后read_final进入Coda。六独立Linear960→5含bias，共28830参数。完整反传，不detach/除2，不添加adapter/LoRA/额外norm/中间CE。

数据固定为完整封存S2：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2
```

原录音映射、train.json/selection/TSV/map/audio_audit seal、全部行及原题选gold保持；AVQA旧chunk仅溯源。S2监督完整直接答案及EOS，沿用lowercase/ASCII/native prune/精确 ` answer: `、`SEP/audio50/SEP/prompt/full answer/EOS0`，PAD和EOS0以mask区分。动态右padding、8192实际context、max_tokens=None，禁止旧500限制或截断。CPU只核metadata/text，不重新stat/open/hash/decode全库音频；节点按需SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50。坏音频集体失败，不跳题。

固定 **2epochs / 8GPU × micro4 × GA4 = GBS128 / seed1234**。每轮randperm(seed+epoch)，无放回/补齐/丢尾/跨轮拼尾。按实际S2行数N计算 `ceil(N/128)` 每轮、两倍总步数及ceil5% warmup。历史N272824时每轮2132步、总4264步、warmup214、最后56条（每rank7，micro4+3，实际GA2），总曝光545648；N不是筛选配额。

| 参数类别 | 首次更新 | 峰值 | 最终更新 |
|---|---:|---:|---:|
| Projector | 1e-6 | 1e-5 | 1e-6 |
| LM32层及FinalNorm | 1e-6 | 2e-5 | 2e-6 |
| 六routers | 1e-6 | 4e-5 | 4e-6 |

两轮连续5%linear warmup＋cosine，epoch2不重启。AdamW(.9,.999)/eps1e-8/foreach=False/fused=False；五组为Projector/LM各decay与no-decay及router。矩阵WD.01，Norm/bias和router WD0。GA/DDP后global clip1一次；非有限直接失败。loss为每rank-local micro有效目标token均值，再对实际micro和活跃rank平均，沿用早期356M microbatch均值CE；仅最终出口CE，无辅助loss。

全FP32参数/激活/梯度/moments，dropout0，无AMP/TF32/Scaler/KV cache/activation checkpointing。冻结Whisper/pooler并保持eval、SEP、绑定embedding/head；Projector/LM32/FinalNorm/routers从首步训练。

shared-first后台原字节staging，两轮共用私有 `/dev/shm/samsone356m_mesh_aggressive_stage2_<token>`。原字节＋32GiB训练余量、源前后stat/目标size、完整后optimizer边界全rank切换、owner/token清理和退出先回收线程保持。最长S2样本actual micro4/GA4的两次临时更新覆盖Adam moments后精确还原参数/RNG，丢临时optimizer、不消费正式步；OOM不自动改batch/精度或截断。

## 同步与正式提交

本地仓库根审阅清单后由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_aggressive_init_stage2/sync_files.txt
git diff --cached --stat
git commit -m "Add aggressive-source MeSH Stage2 on sealed S2"
git push
```

远程仓库根预览并正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh
```

默认pdgpu-3090/8GPU/64CPU/256G/单节点，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、环境mellow_c8204d8/Transformers4.54.1。CPU完整准入成功后仅一次八卡vc提交。`--check-args`纯Bash预览，不导入ML、不读资产、不提交；`--preflight-only`只CPU完整准入，零vc。首次不传resume，指定激进版23086已是默认来源。数据无需重新准备。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh --preflight-only
```

## 输出与完整恢复

独立route `samsone356m_mesh_l14_28x2_aggressive_init_stage2_5slot_fp32_2epochs_gbs128_v1`，schema456、stage=`MESH_AGGRESSIVE_STAGE2`。默认 `outputs/RSmol/<route>/formal_<timestamp>/formal/`，日志及准入配置位于 `code/RSmol/log/samsone356m_mesh_l14_28x2_aggressive_init_stage2/`，索引缓存为新route下index_cache。原版Stage2、baseline和激进版Stage1的目录保持独立。

每1000步及warmup/轮边界/最终步保存完整checkpoint，保留三关键点和最近2个普通快照。历史N下保存214/1000/2000/2132/3000/4000/4264。模型全state含已学router、五组具名Adam moments/nextLR、epoch/update游标、每rank Python/NumPy/CPU/CUDA RNG及来源/数据/代码/环境合同均保存。

完整恢复只接受本新路线、原outer、同合同的最新未完成快照，拒Stage1 schema451/453、原版Stage2 schema454、baseline455、错stage/route/库存/学习率或moments。不重新施加初始化bias；CPU及节点复核resume bytes/SHA，metrics先备份后恢复到durable checkpoint步数。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh \
  --resume-checkpoint /absolute/original_aggressive_stage2_outer/formal/checkpoints/model--step-STEP.ckpt
```

每update记录CE/实际GBS/五LR/clip前后norm/六路由器有效token概率及熵/音频读取模式。完成须两轮精确覆盖、总曝光2N、冻结保持、最终checkpoint完整重读一致、training_report PASS及TRAINING_PASS。CPU READY或SUBMITTED只表示准入/入队。

## 本地验证范围

入口为 `tests/validate_samsone356m_mesh_aggressive_stage2.py`，支持 `--dependency-dir` / `--dll-dir` 引用现有离线依赖。覆盖实际小宽32层/47次执行模型经过训练更新后，带明确合成23086完成元数据的aggressive453 producer载荷；严格继承、原451拒绝、来源recipe/冻结/tie/库存校验；与原Stage2同权重前向/梯度/采样/全部4264步LR-WD对齐；真实S2封存/完整tokenizer/音频、五槽独立公式/CE梯度、960/2560/15:5 meta库存；双Gloo不等目标长度/空rank、33行两轮micro4/GA4完整trainer及轮内/轮边界模型/Adam/RNG恢复、staging/最长探针、Bash准入失败零提交/一次八卡提交。

报告：`audit_reports/samsone356m_mesh_aggressive_stage2_validation.json` 与 `samsone356m_mesh_aggressive_stage2_delivery.json`。发布构造、小音频encoder/features、合成完成元数据和conda/vc为明确夹具；本地不读取生产checkpoint或全库真实音频，不安装依赖或提交GPU。真实CUDA/NCCL显存、吞吐和收敛须远程运行验证。

本轮最终 **20/20通过，零跳过**，完整入口248.378秒，源码稳定，313份旧文件保持原字节，569条同步路径存在且未被忽略；Python3.10 AST、Bash和README命令检查通过。已在原Stage2使用的既有离线环境完成真实双Gloo验证。本机另一PyTorch2.9构建缺少可用Gloo设备，未用于最终分布式结论；未安装或修改任何环境。测试worker显式选择127.0.0.1原生Gloo设备，生产NCCL配置不受影响。

已验证的本地命令（环境目录仅本机使用，不上传）：

```powershell
python -B tests/validate_samsone356m_mesh_aggressive_stage2.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```
