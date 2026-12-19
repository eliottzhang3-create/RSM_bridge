# Samsone356M原生32层baseline Stage2：继承最终23086，封存S2训练两轮

本包从原生baseline训练设施复制隔离，复用MeSH Stage2的S2读取、准入和模型-only来源迁移规则。
本地Windows只维护核心代码，经用户GitHub同步；生产权重、数据、音频和GPU运行在远程Linux。
274份Stage1/MeSH Stage2/共享依赖原字节保护见`parent_sources.json`，已有路线保持不变。

## 来源与模型-only初始化

`--checkpoint`默认用户指定baseline Stage1最终：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/formal_20261218_125241320883722/formal/checkpoints/model--step-23086.ckpt
```

严格核baseline route/schema452/NONLOOP、最终23086/cursor[2,0]/2epochs、来源recipe/geometry/context8192、contract checksum及scheduler完成元数据。
完整state键/shape/FP32有限值、冻结值/冻结checksum、绑定embedding-head别名及四组具名训练库存必须一致。
全部已训练Projector/LM32/FinalNorm和冻结参数逐值继承，不以发布参数覆盖学习结果。
`--base-checkpoint`默认`models/Samsone/samsone_356m_model_bf16.ckpt`，只用于原生构造与冻结值参照，
SHA锁定`8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
先原生构造后strict覆盖完整Stage1模型，逐tensor核值；无结构改造、无新增参数。
完整torch.load仍会读取来源载荷，但不构造/恢复来源optimizer、moments、scheduler、RNG或游标，不扫描Stage1数据。
Stage2以新optimizer/schedule/seed和新step0开始，CPU与节点均绑定来源和发布参考bytes/SHA。

## 原生架构及与MeSH Stage2的对照

直接原生`LlamaModel`，32×960/FF2560/15:5GQA/原RoPE和epsilon/34111裁剪词表，embedding与head继续绑定。
L1→…→L32→FinalNorm/head，物理/逻辑均32；无循环、memory/router、gate、LoRA、step embedding或额外Norm。
模型原Parameter对象与单遍前向保留；只有训练范围、dropout0、FP32和no-cache设置与对应训练配方一致。

与MeSH Stage2匹配同S2数据/token处理、seed/逐轮排列/逐rank窗口、2epochs、GBS128、loss、共有参数每次LR和WD。
两条路线分别继承各自Stage1结果，已学参数数值不要求彼此相同；原生32次执行和MeSH47次/28830额外参数不属于等FLOPs对照。

## S2数据与完整监督

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2
```

`data.py`与MeSH Stage2逐字节相同；核sealed manifest/train.json/selection/TSV/audio_path_map/audio_audit完整覆盖。
所有封存S2行及完整直接答案、原题目/选项顺序/gold保持，不重建、过滤、去重或补回已排除数据。
sample_key映射到原录音，AVQA旧chunk仅溯源，不进入训练。
CPU使用原S2 verifier的check_audio=False，仅核metadata与文本，不stat/open/hash/decode原音频或重跑全库时长审计。
原生lowercase/ASCII/空白规范/prune map及精确` answer: `；序列`[SEP][audio50][SEP][prompt][完整答案][EOS0]`。
仅完整目标及EOS监督，EOS/PAD同0由mask区分；动态右padding，8192实际上下文，AudioLM max_tokens=None。
不引入旧S2的500token限制，不截断或偷偷丢行；超限明确失败。
节点staging核封存stat，训练按需SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50；坏音频报告身份并集体失败。

## 训练预算与优化器

2epochs，严格8GPU×micro4×GA4=GBS128，seed1234，每轮randperm(seed+epoch)全量无放回。
不补齐重复、不丢尾、不跨轮拼尾。实际N由seal读取，steps/epoch=ceil(N/128)，总步2倍，warmup=ceil(total*5%)。
若历史N仍272824，则每轮2132/共4264更新、214warmup、尾56（每rank7，micro4+3，实际GA2），总545648曝光。
上述N是例子，不硬编码筛选配额或复用Stage1的23086日程。

| 参数类别 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 1e-5 | 1e-6 |
| LM32/FinalNorm | 1e-6 | 2e-5 | 2e-6 |

5%linear warmup后cosine，两轮连续不重启；Projector/LM各自decay和no-decay，四具名optimizer组。
AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01，Norm/biasWD0。
FP32参数/激活/梯度/moments，dropout0，无AMP/TF32/GradScaler/KV cache/activation checkpoint。
冻结Whisper/pooler且eval、SEP、绑定embedding/head；首步开始训练Projector/LM32/FinalNorm。
GA/DDP后全训练参数一次globalclip1再optimizer.step，非有限失败不跳步。
loss同MeSH Stage2：每rank-local micro有效目标token均值，再平均实际micro次数与活跃rank，非整update统一token均值。
空rank只作零loss图同步占位，不计曝光；最终一次CE，无辅助项或router指标。

## 作业与数据生命周期

同8GPU/64CPU/256G/单节点/pdgpu-3090/原镜像/mellow_c8204d8/Transformers4.54.1。
shared-first后台原字节staging至私有`/dev/shm/samsone356m_nonloop_stage2_<token>`，两轮一份；
源前后stat/目标size、raw+32GiB训练余量/owner-token清理，复制完整后optimizer边界所有rank统一切换。
退出先停并回收producer和解码线程，再清精确本私有目录。
最长S2序列actual micro4/GA4两次临时更新覆盖Adam moments显存，之后精确恢复模型/RNG并丢临时optimizer，不消费正式步。
OOM不自动降batch/精度或截断。生产显存/吞吐和收敛仍需远程GPU证据。

## 同步与正式提交

本地仓库根由用户审阅后提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_nonloop_baseline_stage2/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M native baseline stage2 from final23086"
git push
```

远程RSLAM根运行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_nonloop_baseline_stage2_3090.sh --check-args
bash code/RSmol/run_samsone356m_nonloop_baseline_stage2_3090.sh
```

CPU完整准入成功后只提交一次八卡vc。--check-args纯预览，不加载ML/资产或提交；--preflight-only只CPU不提交。
首次不传--resume-checkpoint，baseline Stage1来源已为默认--checkpoint，发布参照为--base-checkpoint。
S2无需重新准备，支持路径/workers/host-memory/queue覆盖，固定batch与精度。

## 独立输出与完整恢复

route `samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1`、schema455、stage=NONLOOP_STAGE2。
默认outer为`outputs/RSmol/<route>/formal_<timestamp>/`，产物在formal/；日志准入配置为`code/RSmol/log/samsone356m_nonloop_baseline_stage2/`。
文本索引独立缓存，不覆盖S2或其他训练产物。
完整state含模型/四组具名Adam moments/nextLR/游标/各rank Python-NumPy-CPU-CUDA RNG/来源-发布-数据-代码-环境合同。
每1000及warmup/轮边界/最后步保存，三关键点及最近2普通保留；N272824时214/1000/2000/2132/3000/4000/4264。
只本Stage2原outer最新未完成同合同snapshot full-resume，拒Stage1452、MeSH454/其他route或错组moment/LR。
CPU绑定resume bytes/SHA，节点加载前后重核，metrics备份回退，不reset已训练参数、optimizer、LR和RNG。

```bash
bash code/RSmol/run_samsone356m_nonloop_baseline_stage2_3090.sh \
  --resume-checkpoint /absolute/original_stage2_outer/formal/checkpoints/model--step-STEP.ckpt
```

每update记录CE、实际GBS、四LR、clip前后norm和读取模式。最终两轮精确覆盖、动态total及2N曝光、冻结保持、
最后完整checkpoint重读逐值一致与training_report PASS/TRAINING_PASS才算完成；SUBMITTED不代表训练或评测成功。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_nonloop_stage2.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

覆盖schema452最终23086模型-only strict继承/逐tensor及前向一致/新optimizer空/来源RNG不恢复及错误来源拒绝；
使用真实小宽native32训练后tensor＋明确合成最终23086元数据和发布构造夹具，不称生产来源已核验。
原生32层对象/绑定/前向恒等、生产960/2560/15:5 meta库存、完整S2原录音/目标/8192/no500及真实WAV/tokenizer、labels/因果/全层梯度；
与MeSH Stage2文本索引逐记录、所有更新LR/WD/几何/排列/窗口一致；独立micro均值梯度参考、双Gloo micro4/GA4从已训练来源初始化，
33行两轮含单真实样本空rank尾批、轮内/轮边界模型/四组Adam/RNG完整恢复、最长探针还原、staging/owner、实际Bash（conda-vc为夹具）。
报告为`audit_reports/samsone356m_nonloop_stage2_validation.json`和delivery.json；实际生产checkpoint/音频、CUDA/NCCL需远程运行证明。

最终本地验收 **17/17通过，0跳过**，含交付检查139.249秒；源码测试期稳定、274份保护文件不变。
真实双Gloo使用micro4/GA4、已训练小宽原生baseline来源初始化、33行S2两轮含单真实样本空rank尾批，
轮内和轮边界恢复时模型/四组AdamW/RNG精确一致，继续训练在FP32容差内一致。
来源完成23086元数据/发布构造/小音频模块/conda-vc均是明确夹具，未读远程生产checkpoint/音频或执行CUDA/NCCL。
沙箱拒绝读取现有torchaudio依赖后，经本次命令批准仅在本地沙箱外离线验证；未安装联网或提交生产GPU。
