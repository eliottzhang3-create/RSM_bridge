# Samsone134M SPRI-4 Stage1 正式训练

从 `samsone_s2_full_finetune` 复制隔离；原训练器和数据 producer 不修改。
本地仅代码，用户经 GitHub 同步到远程 Linux；模型、v4 manifest、音频和训练输出均在服务器。
本次直接修改现有入口 `run_samsone_spri_stage1_3090.sh`，不另建训练路线目录。
不自动 commit/push、安装依赖或提交作业。`parent_sources.json` 保存母本16文件原字节摘要。

## 固定合同

- 数据：已成功生成的 `data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4`，1477384行。
  AudioMCQ直接答案570625、完整CoT149899；ReasonAQA MCQ348411、yes/no6625、开放问答333969、caption67855。
  只剔除108条双音频ReasonAQA，普通ReasonAQA选择题保持现成重排及gold对应。
  不重新合并manifest，不访问v2/v3或历史源文件；直接检查v4封存metadata并生成训练必需的原生token索引。
  已有text audit逐值复核；新增开放问答/caption/完整CoT正常分词，无须伪造旧审计。
  CPU准入不stat/读取/解码音频、不做时长审计、不丢行或截断。
- 发布初始化：`models/Samsone/samsone_134m_model_bf16.ckpt`，严格完整加载后FP32。
  保留原30层/576宽/1536 FFN/9:3 GQA/34111绑定词表。
- L6–25（0基5–24）的FFN改为Shared1＋Routed4、Top2、选中权重重新归一化，Shared始终相加。
  每个expert维持完整1536宽；无循环、LoRA、capacity丢token或分组路由配额。
- Shared完整复制dense；Routed Gate/Up复制dense。Down紧凑FP64 SVD按降序连续分两个谱组，
  每组288方向、两个expert；组残差Fro归一到原Down的1e-3，分母1e-12，随后独立seed加入std1e-5噪声。
  Router std1e-3。CPU只转换一次、保存完整FP32 artifact，各rank只恢复它，不再SVD。
  artifact含每层残差/噪声/实际Down范数与固定输入上的dense输出偏差。
- 全程FP32/noAMP/noTF32/noScaler，Dropout全部0，关闭训练KV cache和activation checkpointing。
  冻结Whisper/pooler并eval、SEP和绑定embedding/head；其余Projector/LM全部可训练。
- 8卡×micro4×GA4=GBS128、1epoch、seed1234、全局无放回shuffle、不补样或丢尾批。
  11543更新，最后8条每rank一条，实际仅一个micro。
- AdamW(.9,.999)/eps1e-8。主干矩阵WD.01、Norm/bias0，routed全部.01，Router0。
  五组为backbone_decay/backbone_no_decay/routed_down/routed_gate_up/router。
- 首1154次更新Router、Routed Down、Projector和LM主干（Attention/Norm/未替换FFN/Shared），不更新Routed Gate/Up。
  未来参数从起始即注册DDP，GA/DDP后将Gate/Up grad设None，因而没有weight decay或Adam state；第1155次Gate/Up的Adam step从1开始。
- 全局warmup578更新：首更新1e-6，warmup末分别达主干1e-5/expert4e-5/router8e-5；
  之后cosine，最后11543分别1e-6/4e-6/8e-6。
  Gate/Up第1155次1e-6，以200个点严格线性升至第1354次当时expert全局LR，
  第1355次起继续全局曲线；其它组不重启scheduler。
- GA/DDP结束后只对实际更新参数一次global clip1，NaN/Inf报错，不推进optimizer。

## 原生序列与损失

保留原训练器SoundFile FP32→各声道16k→mono→前30秒/右补480000→Whisper50流程。
同一原录音映射照v4保存，不读取历史chunk1/chunk2。不新增prompt指令、不改选项或监督。
使用原生小写/空白/ASCII/重复符号规范化，题面和完整答案分别编码，再拼接：

```text
SEP / audio50 / SEP / normalized_input + " answer: " / normalized_full_answer_or_CoT / EOS0
```

仅完整答案＋EOS参与原生HF shifted CE。现有EOS/PAD同0，按mask和真实边界保留EOS；
移除旧500上限，使用实际LM `config.max_position_embeddings`（包含52音频/SEP位置）。
保留完整CoT/开放答案；超出模型原生上下文时携sample_key明确报错，不截断或跳过。
动态padding；CPU token索引保存pre/post/response，训练时不再清洗或分词。
v4中原题文字保持；不因题面含reason/because而改写或过滤。

`L=CE+0.01*mean20(LB)+0.0001*mean20(z)`。
CE按整个update全部rank/GA的有效答案＋EOS token求全局均值。
LB/z在每个rank-local micro独立算，使用完整有效attention mask（包含audio/SEP/prompt/answer/EOS），
排除padding和物理dummy，再mean20层，最后对实际非空rank-local micros等权平均。
LB为`4*sum(count_top2_e/(2N)*mean_valid_full_softmax_e)`，z为有效位置完整四logits的logsumexp平方均值。
DDP前CE乘world/N_answer，aux乘world/M_nonempty，不再额外除GA。

未选中expert使用单token零输入dummy forward乘零接回输出；空rank同时保留Router的零依赖。
dummy不进入路由计数或损失分母。所有rank前反传与collective次数相同。

## Git同步与正式提交

本地仓库根审阅新增文件后，用户自行同步：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_stage1/sync_files.txt
git diff --cached --stat
git commit -m "Fix SPRI FP32 causal probe tolerance and diagnostics"
git push
```

远程仓库根，先同步并只读预览（无模型/数据加载、无提交）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_spri_stage1_3090.sh --check-args
```

正式启动（一次命令，CPU准入成功后只提交一个8卡作业）：

```bash
bash code/RSmol/run_samsone_spri_stage1_3090.sh
```

默认8×pdgpu-3090/64CPU/256G/1node，沿用镜像
`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和 `mellow_c8204d8`。
如使用5090队列，明确指定，数值合同/GBS保持相同：

```bash
bash code/RSmol/run_samsone_spri_stage1_3090.sh --queue pdgpu-5090
```

只运行CPU准入、token索引和SVD artifact、不提交GPU：

```bash
bash code/RSmol/run_samsone_spri_stage1_3090.sh --preflight-only
```

正式命令会复用同身份的索引和初始化缓存。数据/代码/tokenizer/发布checkpoint身份变化会使用新缓存，
不复用其它训练路线的权重、optimizer或scheduler。不接受旧S2或v3/schema41完整状态恢复。

可指定`--data-dir`、`--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--output-dir`（外层目录）、
`--index-cache-root`、`--initialization-cache-root`、`--stage-workers`、`--loader-workers`和`--memory-gib`。
默认路径以`/hpc_stor03/sjtu_home/jinwei.zhang`为根，已有`/mnt/cloudstorfs/...`挂载可显式传参。
CPU准入只用v4继承的文件大小计算已知预算下界，缺size的记录保持null并明确打印pending。
节点开始staging时只对缺size的唯一路径取文件stat，补齐实际大小后检查tmpfs/cgroup空间及32GiB训练余量。
不为补size打开音频或检查时长。容量不足报错，需要时用户增大`--memory-gib`，不自动改训练参数。

## 节点执行与staging

CPU准入只检查metadata/tokenizer/模型，**不stat/读取/解码音频**。
节点复核封存身份，rank0后台4线程原字节复制唯一音频到独占`/dev/shm/samsone_spri_s1_<token>`。
训练先读共享盘；全复制完成后在optimizer边界全卡统一切到tmpfs，不混用逐文件切换。
沿用源size/mtime及同节点复制前后stat检查、目标大小检查；原音频不改，cleanup验证owner。
节点私有目录的`staging_plan.json`记录完整实际bytes和补size文件数；这属于复制准备，不是时长审计。

正式更新前，新作业自动对最长保留序列重复到真实micro4/GA4，运行阶段A、B梯度/显存探针，
阶段B同时运行梯度分解诊断。探针后完整恢复模型、清空临时optimizer和梯度、恢复各rank RNG，
不消费正式updates；失败则停止。结果在`formal/node_smoke.json`，resume要求匹配既有成功记录。
此探针验证最长序列的训练显存；不声称预先解码验证了所有音频或模型收敛。

source probe的前缀/完整序列和未来token扰动比较统一采用FP32容差`rtol=1e-4, atol=1e-4`，
不再要求未来扰动后的前缀logits逐位相同。改变未来token会改变专家dispatch批次大小，
GPU GEMM形状变化可能引入小幅浮点差异。NaN/Inf、超过容差的差异仍失败；首答案token的argmax、
labels/SEP/EOS和30层轨迹检查保留。
`SOURCE_PROBE_PASS`及`formal/config_audit.json`的`source_probes`保存逐样本`logit_comparisons`，
包含两项比较的rtol/atol、logit数量、最大绝对误差及最大`error/(atol+rtol*abs(reference))`，通过时该比值应不超过1。
旧作业在source probe阶段失败时尚无正式更新，重新运行提交入口会创建新输出；不使用`--resume-checkpoint`或旧admission。

## 日志与完整恢复

`formal/metrics.jsonl`每更新持久写入，控制台每10步和关键诊断步打印：

- CE、原始mean20 LB/z及各自加权值、五组实际/下一更新LR。
- clip前后全局梯度范数、A/B阶段、有效GBS、答案token分母和非空rank-micro分母。
- 完整20×4 routed assignment counts/share，share=count/(2N)，均衡参考25%，每层合计100%；
  有效token数与Router熵。Shared常开，不计入四专家份额。
- 数据等待、计算耗时、样本/秒、共享/local读取模式、CUDA峰值分配字节。

每100更新及1/2/1154/1155/1354/1355/11543记录精确加权`grad_norm(aux)/grad_norm(CE)`：
同一个已解码update在`no_sync`内重放CE backward，显式跨卡平均CE梯度；
再正常执行总loss的DDP backward，裁剪前用`g_total-g_CE`取得加权aux梯度。
只对当前实际更新参数统计，另列Router专属比值和分子/分母范数，CE近零明确标记。
不使用`autograd.grad`处理DDP训练参数。探针保存恢复RNG，不推进参数或Adam，不累计第二份路由统计。
会增加诊断步耗时；路由/普通loss日志不增加反传。

每1000更新及1154/1354/11543保存schema42完整checkpoint；关键边界保留，普通checkpoint保留最近2份。
包含MoE模型、固定具名optimizer库存、Gate/Up局部Adam步数、五组next LR、阶段、各rank RNG、
数据游标与完整数据/初始化/代码/环境合同。

同一输出根从最新未完成checkpoint恢复（参数替换成实际文件）：

```bash
bash code/RSmol/run_samsone_spri_stage1_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2/formal_RUN/formal/checkpoints/model--step-1000.ckpt
```

wrapper从checkpoint推导原外层目录，拒绝跨数据/实现/环境恢复和覆盖未知非空输出；
存在更新checkpoint时拒绝回退。metrics超出checkpoint的尾部先备份再恢复准确前缀。
作业完成必须有`formal/training_report.json`的`status=PASS`、`optimizer_steps=11543`、
`complete_one_epoch_coverage=true`、`total_training_rows=1477384`和最终`model--step-11543.ckpt`重载检查通过。
只有提交回执不代表训练完成。

## 本地验收

使用现有本地依赖，不安装：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_stage1.py --dependency-dir .eureka_test_deps --dependency-dir .hrm_test_runtime/audio_packages --report-path audit_reports/samsone_spri_stage1_probe_fix_validation.json
```

真实小native30/34111词表、完整官方tokenizer、合成可解码WAV与原生16k预处理、封存v2→v3→v4六视图token索引，
完整>500 token CoT的原生前向、超原生上下文拒绝、无音频stat/open且无父清单依赖的CPU索引、staging补size，
独立MoE/损失/梯度参考及两个真实Gloo进程执行生产trainer/空rank尾批/解冻恢复。
音频encoder/features与Bash conda/vc接口为明确夹具，Windows既有torchaudio CPU ABI适配仅在测试启动器中。
实际发布权重、生产音频全库、8GPU CUDA/NCCL、显存吞吐与最终收敛仍须远程验证。
本轮报告为`audit_reports/samsone_spri_stage1_probe_fix_validation.json`；此前v3/v4报告保留历史。
数值回归覆盖日志中3.27e-5漂移可通过、明显前缀变化和NaN/Inf拒绝，以及实际native30探针和首token argmax门槛。
