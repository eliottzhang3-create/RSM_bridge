# Samsone134M SPRI-4 Stage1 正式训练

从 `samsone_s2_full_finetune` 复制隔离；原训练器和数据 producer 不修改。
本地仅代码，用户经 GitHub 同步到远程 Linux；模型、v3 manifest、音频和训练输出均在服务器。
不自动 commit/push、安装依赖或提交作业。`parent_sources.json` 保存母本16文件原字节摘要。

## 固定合同

- 数据：`data/Mizar/samsone134m_spri_stage1_mcq_single_no_cot_v3`，925596行。
  AudioMCQ570560、ReasonAQA MCQ348411、ReasonAQA yes/no6625；原149877 CoT来源行已剔除。
  仅复核已有封存metadata，再构建原生token索引并核每行ID摘要；不重做音频解码审计。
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
  7232更新，最后28条按rank分为4/4/4/4/3/3/3/3，实际仅一个micro。
- AdamW(.9,.999)/eps1e-8。主干矩阵WD.01、Norm/bias0，routed全部.01，Router0。
  五组为backbone_decay/backbone_no_decay/routed_down/routed_gate_up/router。
- 首723次不更新Routed Gate/Up。未来参数从起始即注册DDP，GA/DDP后将Gate/Up grad设None，
  因而没有weight decay或Adam state；第724次Gate/Up的Adam step从1开始。
- 全局warmup362更新：首更新1e-6，warmup末分别达主干1e-5/expert4e-5/router8e-5；
  之后cosine，最后7232分别1e-6/4e-6/8e-6。
  Gate/Up第724次1e-6，以200个点严格线性升至第923次当时expert全局LR约3.9410924e-5，
  第924次起继续全局曲线；其它组不重启scheduler。
- GA/DDP结束后只对实际更新参数一次global clip1，NaN/Inf报错，不推进optimizer。

## 原生序列与损失

保留原训练器SoundFile FP32→各声道16k→mono→前30秒/右补480000→Whisper50流程。
同一原录音映射照v3保存，不读取历史chunk1/chunk2。不新增prompt指令、不改选项或监督。
使用原生小写/空白/ASCII/重复符号规范化，题面和完整答案分别编码，再拼接：

```text
SEP / audio50 / SEP / normalized_question_choices + " answer: " / normalized_answer / EOS0
```

仅完整答案＋EOS参与原生HF shifted CE。现有EOS/PAD同0，按mask和真实边界保留EOS；
最大500含52音频/SEP位置，不截断。CPU token索引保存pre/post/response，训练时不再清洗或分词。
v3中原题文字保持；不因题面含reason/because而改写或过滤。

`L=CE+0.002*mean20(LB)+0.0001*mean20(z)`。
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
git commit -m "Add isolated Samsone134M SPRI-4 stage-one training"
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
不复用其它训练路线的权重、optimizer或scheduler。不接受旧S2完整状态恢复。

可指定`--data-dir`、`--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--output-dir`（外层目录）、
`--index-cache-root`、`--initialization-cache-root`、`--stage-workers`、`--loader-workers`和`--memory-gib`。
默认路径以`/hpc_stor03/sjtu_home/jinwei.zhang`为根，已有`/mnt/cloudstorfs/...`挂载可显式传参。
CPU准入核实际唯一音频bytes＋32GiB余量；超过申请内存时在提交前报所需GiB，用户据此增大`--memory-gib`。
节点再检查tmpfs/cgroup真实剩余空间，容量不足直接失败，不自动换micro、降精度或丢数据。

## 节点执行与staging

CPU准入只检查metadata/tokenizer/模型，**不解码音频**。
节点复核封存身份，rank0后台4线程原字节复制唯一音频到独占`/dev/shm/samsone_spri_s1_<token>`。
训练先读共享盘；全复制完成后在optimizer边界全卡统一切到tmpfs，不混用逐文件切换。
沿用源size/mtime及同节点复制前后stat检查、目标大小检查；原音频不改，cleanup验证owner。

正式更新前，新作业自动对最长保留序列重复到真实micro4/GA4，运行阶段A、B梯度/显存探针，
阶段B同时运行梯度分解诊断。探针后完整恢复模型、清空临时optimizer和梯度、恢复各rank RNG，
不消费正式updates；失败则停止。结果在`formal/node_smoke.json`，resume要求匹配既有成功记录。
此探针验证最长序列的训练显存；不声称预先解码验证了所有音频或模型收敛。

## 日志与完整恢复

`formal/metrics.jsonl`每更新持久写入，控制台每10步和关键诊断步打印：

- CE、原始mean20 LB/z及各自加权值、五组实际/下一更新LR。
- clip前后全局梯度范数、A/B阶段、有效GBS、答案token分母和非空rank-micro分母。
- 完整20×4 routed assignment counts/share，share=count/(2N)，均衡参考25%，每层合计100%；
  有效token数与Router熵。Shared常开，不计入四专家份额。
- 数据等待、计算耗时、样本/秒、共享/local读取模式、CUDA峰值分配字节。

每100更新及1/2/723/724/923/924/7232记录精确加权`grad_norm(aux)/grad_norm(CE)`：
同一个已解码update在`no_sync`内重放CE backward，显式跨卡平均CE梯度；
再正常执行总loss的DDP backward，裁剪前用`g_total-g_CE`取得加权aux梯度。
只对当前实际更新参数统计，另列Router专属比值和分子/分母范数，CE近零明确标记。
不使用`autograd.grad`处理DDP训练参数。探针保存恢复RNG，不推进参数或Adam，不累计第二份路由统计。
会增加诊断步耗时；路由/普通loss日志不增加反传。

每1000更新及723/923/7232保存schema41完整checkpoint；关键边界保留，普通checkpoint保留最近2份。
包含MoE模型、固定具名optimizer库存、Gate/Up局部Adam步数、五组next LR、阶段、各rank RNG、
数据游标与完整数据/初始化/代码/环境合同。

同一输出根从最新未完成checkpoint恢复（参数替换成实际文件）：

```bash
bash code/RSmol/run_samsone_spri_stage1_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_l6_25_fp32_1epoch_gbs128_v1/formal_RUN/formal/checkpoints/model--step-1000.ckpt
```

wrapper从checkpoint推导原外层目录，拒绝跨数据/实现/环境恢复和覆盖未知非空输出；
存在更新checkpoint时拒绝回退。metrics超出checkpoint的尾部先备份再恢复准确前缀。
作业完成必须有`formal/training_report.json`的`status=PASS`、`optimizer_steps=7232`、
`complete_one_epoch_coverage=true`、`total_training_rows=925596`和最终checkpoint重载检查通过。
只有提交回执不代表训练完成。

## 本地验收

使用现有本地依赖，不安装：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_stage1.py --dependency-dir .eureka_test_deps --dependency-dir .hrm_test_runtime/audio_packages
```

真实小native30/34111词表、完整官方tokenizer、合成可解码WAV与原生16k预处理、封存v2→v3→token索引，
独立MoE/损失/梯度参考及两个真实Gloo进程执行生产trainer/空rank尾批/解冻恢复。
音频encoder/features与Bash conda/vc接口为明确夹具，Windows既有torchaudio CPU ABI适配仅在测试启动器中。
实际发布权重、生产音频全库、8GPU CUDA/NCCL、显存吞吐与最终收敛仍须远程验证。
