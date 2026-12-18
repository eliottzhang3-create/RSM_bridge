# Samsone356M MeSH Stage2：Stage1最终23086模型初始化，封存S2训练两轮

本包从原版MeSH两轮训练设施复制隔离，接入旧356M S2原录音manifest读取和严格模型-only迁移。
本地Windows维护代码，用户经GitHub同步，生产权重、数据、音频及训练输出在远程Linux。
245份原版/激进MeSH、非循环baseline、旧356M/Speech与共享依赖原字节保护见`parent_sources.json`。

## 默认来源与继承边界

`--checkpoint` 默认是用户指定原版MeSH完整Stage1最终checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt
```

严格核schema451、原版route/MESH标记、step23086/cursor[2,0]/2epochs、来源recipe/geometry/context8192、
contract自身checksum、发布初始化SHA、模型state键/shape/FP32有限值、绑定head别名、冻结值和五组具名库存。
只加载完整模型：已训练Projector、全部LM32/FinalNorm及六个router的weight/bias全部逐值继承。
不重置router零weight或任何初始bias，不使用激进版初始化，不恢复来源optimizer/moments/scheduler/RNG/游标。
完整torch.load仍读取checkpoint载荷，但不会创建来源optimizer或安装来源训练状态；不扫描Stage1数据或旧staging。
本Stage2从新step0、新AdamW/scheduler和seed开始。

`--base-checkpoint`默认原发布356M，仅用于原生架构构造及冻结值参照：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

发布SHA锁定`8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
先构造原生32层/安装相同MeSH，再strict加载Stage1全state；发布值不会覆盖已学参数。
CPU准入与节点加载绑定Stage1和发布参照bytes/SHA，路径挂载别名不作为内容身份。
完整360M配置/tokenizer随包，仅用于构造/分词，不下载基础权重。

## 保持原版MeSH架构与训练数学

原生32×960、FF2560、15:5GQA、34111裁剪词表和绑定embedding/head。
物理32/逻辑47：layers[0:13]→共享layers[13:28]两遍→layers[28:32]→FinalNorm/head一次。
五槽每forward初始化m0为Prelude前完整多模态embedding、其余零，全部槽加性可写。
pre两router query和值为Prelude输出；loop两router query为对应Core输入、write值为Core输出；第二次写后read_final进Coda。
六个独立Linear960→5含bias，共28830个MeSH参数，完整继承已学值；两遍完整反传，不detach/除2。
原RoPE/token位置、无KV cache/activation checkpoint、无LoRA/额外Norm/gate/中间CE保持。
`recurrent.py/optimization.py/smoke.py`与Stage1母本原字节一致。

## S2 manifest与原录音

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2
```

格式`samsone_s2_original_recording_paths_filtered_v2`，完整复用seal、train.json、selection、TSV、audio_path_map和audio_audit元数据。
S2提供完整直接答案；保留所有封存行、原问题/选项顺序/gold，不重合并/筛选/补回排除行或去重。
按sample_key读取已核定原录音路径，AVQA旧chunk路径仅溯源，不用于训练。
metadata-only verifier复用原S2完整覆盖/绑定检查，`check_audio=False`；CPU不stat/open/hash/decode原音频或审计时长。
节点raw staging按封存stat检查真实文件；正式训练才按需SoundFile解码，原资产只读。

原生lowercase/ASCII清理/空白规范/prune和精确` answer: `保持。
序列`[SEP][audio50][SEP][prompt][完整直接答案][EOS0]`，仅完整答案和EOS监督，PAD/EOS0按mask区分。
动态右padding、实际8192上下文、AudioLM max_tokens=None，不带旧S2代码500限制，不截断监督；超限明确失败。
SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50，音频编码/projector每forward各一次。
坏音频带sample身份集体失败，不跳样本或换标签。

## Stage2两轮配方

固定8GPU×micro4×GA4=GBS128，2epochs/seed1234，每轮randperm(seed+epoch)，无放回/补齐/丢尾/跨轮拼尾。
所有几何从实际S2 seal行数N重算：steps/epoch=ceil(N/128)、total=2*steps/epoch、warmup=ceil(total*5%)。
若仍为历史N272824，则每轮2132更新、总4264、warmup214、尾56条（每rank7，micro4+3、实际GA2），总曝光545648。
不把历史N当新的筛选配额，不沿用Stage1的23086更新/1155warmup。
loss仍native shifted CE：每rank/micro有效目标token均值，再平均实际micro次数及活跃rank；非整个update统一token均值。
空rank占位图零loss，不计曝光或router统计。仅最终出口CE，无额外辅助loss。

| 参数类别 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 1e-5 | 1e-6 |
| LM32/FinalNorm | 1e-6 | 2e-5 | 2e-6 |
| 六routers | 1e-6 | 4e-5 | 4e-6 |

两轮连续5%linear warmup+cosine，epoch2不重启；五具名组为Projector/LM各decay和no-decay、router。
AdamW(.9,.999)/eps1e-8/foreach-fusedFalse；Projector/LM矩阵WD.01，Norm/bias及routerWD0。
全FP32参数/梯度/moments，dropout0/noAMP/noTF32/noScaler。
冻结Whisper/pooler且eval、SEP和绑定embedding/head；Projector/LM32/FinalNorm/routers从首步全训练。
GA/DDP后一次globalclip1再optimizer.step，非有限直接失败不跳步。

shared-first后台原字节staging到私有`/dev/shm/samsone356m_mesh_stage2_<token>`，两轮共一份。
原字节+32GiB训练余量、源前后stat/目标size、完成后optimizer边界全rank切换/owner-token清理保持。
退出先停止并回收producer/解码线程再清私有目录。最长S2样本actual micro4/GA4两次临时更新覆盖Adam moments显存，
之后精确恢复模型/RNG、丢弃临时optimizer，不消费正式步；OOM不自动改batch/精度或截断。
资源pdgpu-3090/8GPU/64CPU/256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1保持。

## 同步与正式提交

本地仓库根由用户审阅同步清单后提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_stage2/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M MeSH stage2 from final23086 on sealed S2"
git push
```

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_3090.sh
```

CPU完整准入成功后只提交一次八卡vc。--check-args纯预览，无ML/资产读取/提交；--preflight-only只CPU。
首次不传--resume-checkpoint；Stage1最终来源已经是默认--checkpoint，发布参照为--base-checkpoint。
不需要重新准备S2，支持路径/workers/host-memory/queue显式覆盖，batch与精度保持固定。

## 输出、完整恢复与成功判定

独立route`samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1`、schema454、stage=MESH_STAGE2。
默认outer `outputs/RSmol/<route>/formal_<timestamp>/`，产物在formal/；日志/准入配置为`code/RSmol/log/samsone356m_mesh_l14_28x2_stage2/`。
文本索引独立缓存，不写入S2数据或旧Stage1输出。
完整checkpoint保存全模型含已学routers、五组具名Adam moments/nextLR、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG和来源/数据/代码/环境合同。
每1000及warmup/轮边界/最后更新保存，保留三个关键点与最近2普通快照。
例如N272824保存214/1000/2000/2132/3000/4000/4264，最终model--step-4264.ckpt。
只本Stage2原outer最新未完成同合同快照可full-resume，拒来源Stage1451/其它route/错组moment或scheduler；
CPU绑定resume bytes/SHA，节点加载前后复核；metrics备份回退，完整恢复不重置参数/LR/RNG。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_3090.sh \
  --resume-checkpoint /absolute/original_stage2_outer/formal/checkpoints/model--step-STEP.ckpt
```

每update持久化CE/实际GBS/五LR/clip前后norm/六router有效token概率熵/音频读取模式。
最终两轮精确覆盖、动态总更新/2N曝光、冻结保持、最后完整checkpoint重读逐值一致和training_report PASS/TRAINING_PASS才算完成。
READY_FOR_GPU/SUBMITTED不代表生产训练完成或生成准确率。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_mesh_stage2.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

覆盖原版schema451完整模型-only迁移/逐值与输出一致/已学routers不重置/新optimizer空/来源RNG不恢复及错误来源拒绝；
来源为真实小宽native32训练后tensor＋明确合成最终23086合同，发布构造为显式夹具，不能冒充真实生产23086checkpoint验收。
真实封存S2准备/映射/完整direct目标与8192/无500/原录音、完整tokenizer/真实WAV、47轨迹/因果/labels/全部层及routers梯度、
独立MeSH公式与micro均值梯度参考、生产960/2560/15:5 meta库存；双Gloo micro4/GA4/33行两轮含空rank尾批、
轮内/轮边界完整模型/Adam/RNG恢复、最长探针还原、staging/owner及真实Bash单次提交（conda-vc为夹具）。
本地验证报告`audit_reports/samsone356m_mesh_stage2_validation.json`与delivery.json；实际生产权重/音频、CUDA/NCCL显存吞吐和收敛须远程证据。

最终本地验收 **17/17通过，0跳过**，含交付检查232.389秒；测试期源码稳定、245份保护文件不变。
来源迁移测试逐tensor及前向一致、学得router不重置、新optimizer为空；双Gloo micro4/GA4从明确合成Stage1完成合同的已训练小模型开始，
33行S2两轮含单真实样本空rank尾批，轮内和轮边界恢复时模型/五组AdamW/RNG精确一致，续训在FP32容差内一致。
本地小音频模块/发布构造/合成来源完成合同/conda-vc均为明确夹具，未读生产checkpoint/音频或跑CUDA/NCCL。
沙箱拒绝读取现有torchaudio依赖后，经本次命令批准仅在本地沙箱外离线测试，未安装联网或提交生产GPU。
