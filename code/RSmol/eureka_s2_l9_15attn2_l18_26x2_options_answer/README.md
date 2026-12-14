# Eureka：L9～L22两遍 Audio-only KV delta＋叠加LoRA＋双出口普通CE

2026-12-14按用户确认方案直接修改本包和原入口，文件名沿用旧名字；实际结构为L9～22总共两遍，第一/第二字母出口权重.2/.8，第二遍在共享primary上叠加独立pass2 LoRA。旧层内attention2、第三遍及其LoRA/gate/bias已删除。
本地Windows维护核心代码，经用户GitHub同步到远程Linux；发布权重、封存S2、音频和GPU运行在远程。首次从models/Eureka原发布Eureka-Audio-Instruct开始。没有自动安装、联网、commit/push或远程提交。

## 两遍完整block与Audio-only KV

层号1-indexed含端点：Front=L1～8；Core=L9～22十四物理层总共两遍（首次＋一次重复）；Coda=L23～28六层。每遍每层完整执行原Qwen3 Attention/残差/FFN，保留28物理层、hidden2048/MLP6144/16:8GQA/head128、原QK norm/RoPE/151936词表及绑定head。

第一遍完整native序列，各Core层保存自己首次post-QKnorm/RoPE的Audio KV，clone独立存储且保留autograd图。第二遍仅对全部非音频位置重新执行完整block，以原索引重组首次Audio KV和本遍新nonaudio KV；不混入首遍Question/Options/答案KV，不跨层/forward复用，不append或detach。
仅token_type_ids==3为Audio。audio_start/end、音频前的user/模板位置、Question、Options、原生assistant/空think衔接、首答案预测位和完整Answer/EOS均为nonaudio，在第二遍完整更新。Audio在序列内部，因此gather原query索引、scatter原序KV，按全局query/key位置构造因果mask，RoPE不随遍数偏移；不能冻结整个Prefix。

```text
H = Front(X)
U1 = H[nonaudio]
Y1_full = Core(Base + primary, H)
Y1 = Y1_full[nonaudio]
U2 = U1 + sigmoid(b2) * RMSNorm(P*(Y1-U1)) + e2
Y2 = Core(Base + same primary + independent pass2, U2, first_Audio_KV_per_layer)

T1 = Coda(Base + primary, Y1_full) -> FinalNorm -> head
T2 = Coda(Base + primary, scatter(first_L22_Audio_hidden, Y2)) -> FinalNorm -> head
```

P为2048×2048无bias单位阵初始化、回环RMSNorm gamma1/eps1e-5，b2为逐通道logit初始−1（有效sigmoid约.268941），e2独立全零。delta为同遍Y1−U1，残差加回U1；先P再RMSNorm、再gate，仅重入nonaudio，不添加token。T1取原Y1出口，不用重入后的状态；Coda不回流Core。

训练8+14×2+6×2=48次block/Attention/FFN，一次重入、两次FinalNorm；仅最终T2前向8+28+6=42次block、一次FinalNorm。两个出口各走完整共享Coda，Audio行来自同一首次L22 Audio隐藏。

## 冻结、LoRA及精度

全部原Parameter冻结、原模块eval：Whisper、整个音频MoE路由/8experts/末端投影、基础Qwen3矩阵/各norm、embedding/绑定head/FinalNorm。仅原冻结前端no_grad；decoder及复用Audio KV保留完整梯度。

| 路径 | 使用的原矩阵和LoRA | 配置 |
|---|---|---|
| 全28层首次路径与两出口共享Coda | Base＋primary | 七projection，r16/alpha32/dropout0 |
| Core L9～22第二遍 | Base＋同一份可训练primary＋独立pass2 | primary同上；pass2七projection，r16/alpha32/dropout.05 |

七projection为q/k/v/o/gate/up/down。Base只计算一次；primary在两遍间共享Parameter，不复制、不detach、不因第二遍而冻结。pass2为独立增量，首次/Front/Coda不用pass2。两份LoRA各自scale2，A Kaiming/B0，pass2初始化B0时同输入等于primary输出；重复计算/重入整体不要求等于单遍。
先按原基线顺序初始化全部primary，extras在fork CPU RNG内初始化，primary值及安装后CPU RNG保持。
可训练17432576 primary＋8716288 pass2＋4200448 P/norm/b2/e2＝**30349312**；第三遍模块不存在，原参数可训练0。
BF16原模型/前向/低秩矩阵乘法；新增master/梯度/AdamW moments FP32，norm/gate/重入残差/CE FP32累积后回BF16。Whisper/Qwen3均SDPA，无TF32/GradScaler/activation checkpoint，外部use_cache=False。

## 原生数据与分开的普通CE

继续原封存data/Mizar/s2_samsone_paths_filtered_v2的样本/原input/选项/完整answer/录音映射。Eureka原tokenizer/chat template/enable_thinking=False；完整录音SoundFile FP32→mono16k→pad1280→原NumPy mel128/chunk3000，不使用Samsone30秒/audio50/小写ASCII规范化。micro1无padding，完整上下文超32768明确失败，禁止截断；不添加eval专用reply-only句。
原native generation prefix后接原完整答案及一次EOS151645，所有prompt/模板/空think和最后预测前缀token标签仍−100。裸字母用完整Eureka tokenizer核单token/前缀保持，首监督token必须等于原S2答案字母，不重选label。选项gold集合只作合法性检查和诊断，普通CE始终使用原答案的单一首字母target，即使存在文本等价的其他选项也不合并它们的概率作为loss。

```text
L_letter = sum_samples(.2 * CE_raw_T1(first_letter) + .8 * CE_raw_T2(first_letter)) / N_actual
L_text   = sum_T2_raw_remaining_answer_token_CE / U_actual
L_total  = L_letter + 1.0 * L_text
```

两出口均直接使用原始完整151936词表logits和普通单target交叉熵。**不使用LogitNorm、R、tau、选项去均值缩放、范数投影或候选子集softmax**。选项原始模长/均值仅no_grad日志统计，不改变logits或梯度。
文本项仅最终T2首字母之后的分隔符、选项正文和EOS；首字母不重复计入。T1无后续正文loss。head只计算受监督前驱位置，文本按64位置分块，每个位置保持完整词表。
N/U分别覆盖本次update全部rank/GA真实样本与剩余答案token，world/N/world/U抵消DDP平均，不额外除GA；尾批空rank/dummy前向参与通信但贡献和分母为0。推理最终只取T2原始logits。

## 训练、输出与恢复

**8×pdgpu-3090、64CPU/256G/1node、1 epoch、GBS32=micro1×GA4×8、seed1234**。原容器docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1、conda Eureka、Transformers4.57.6。
LR首1e-6→ceil5%warmup1e-4→cosine最后1e-5；矩阵WD.01，新增norm/gate/bias WD0，两组同LR。AdamW(.9,.999)/eps1e-8，全部GA/DDP后一次新增参数global clip1，非finite失败。
完整一轮无补样/丢尾，服务器重核seal；N272824时8526updates、warmup427、尾24，保存4263/8526，keep4。metrics逐步写入、每25步打印total/两出口letterCE/letter_loss/text_loss/N/U、原选项模长-均值-labelmass-准确率、LR/梯度/耗时/显存与循环诊断。

新**schema7**保存完整原/新增state、独立banks/P/norm/b2/e2、具名AdamW/FP32 moments/调度游标/每rank RNG及代码/模型/数据/输入索引/环境合同。拒绝旧schema5三遍、schema6两遍LogitNorm或其他旧checkpoint；首次必须原发布模型新训练，只能本版同合同最新完整未完成checkpoint恢复。输出flock锁、原子保存、恢复metrics先备份后回退、全覆盖/冻值和最终checkpoint逐值重读保持。
默认shared音频；--audio-read-mode stage可后台复制原始字节到作业独有tmpfs，全量+64GiB容量，完整后更新边界切换；只清理owner token匹配目录。CPU准入查seal/stat/tokens和完整模型，无全库音频预解码。
默认输出根：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_l9_22x2_audioKV_delta_ce_addlora_r16a32_bm1_w02w08_bf16_1epoch_gbs32_8gpu3090_v1/formal_TAG/formal`。
日志仍在code/RSmol/log/eureka_s2_l9_15attn2_l18_26x2_options_answer/。

## 同步和正式提交

入口文件名保持。先本地仓库根审阅同步：

```powershell
git add --pathspec-from-file=code/RSmol/eureka_s2_l9_15attn2_l18_26x2_options_answer/sync_files.txt
git diff --cached --stat
git commit -m "Use two-pass additive LoRA and split ordinary CE for Eureka"
git push
```

远程RSLAM根正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh
```

脚本自动激活Eureka，CPU完整准入通过后一次vc，计算节点复核后torchrun8。纯参数预览或仅CPU准入：

```bash
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh --check-args
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh --preflight-only
```

恢复只填写本版原outer root最新完整checkpoint：

```bash
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh \
  --resume-checkpoint /absolute/path/to/formal_TAG/formal/checkpoints/model--step-4263.ckpt
```

正式结束须training_report.json.status=PASS、epochs1/完整覆盖/精确total_steps/最终checkpoint重读通过。Submitted只代表入队。后续评测需schema7与两遍叠加LoRA的专用恢复，不能将checkpoint直接交给旧eval。

## 本地验证

入口tests/validate_eureka_hybrid_options_answer.py，新报告audit_reports/eureka_l9_22x2_addlora_ce_validation.json；旧报告只代表旧实现。
真实小Qwen3-28/Whisper2/MoE、完整tokenizer/151936头/WAV，独立dense QKV/RoPE/softmax/FFN/两遍delta全输出及梯度、单target全词表原始CE及梯度、两出口监督位置、叠加LoRA矩阵及梯度/primary共享、只读Audio KV和无未来泄漏、原native token/监督/冻结值/primary初始化为主要检查。
实际2048/6144/16:8GQA BF16两遍反向，两个真实CPU Gloo进程检验独立global N/U、空micro/尾rank、统一一次clip及完整trainer一轮中断恢复。生产维度库存为meta；生产权重/封存小数据/音频features/vc为显式夹具，CPU音频ABI适配仅测试。未加载远程生产权重、运行CUDA/NCCL/3090或实际提交GPU，显存/吞吐/收敛待服务器运行。

最终完整本地离线CPU **19/19通过、0skip**，主体116.566秒，含交付检查127.934秒；源码身份`76e5751a71322095e19f02e0633276cf02637a4db7ab06673171691439767c68`全程稳定。94份既有来源保持，16份Python3.10语法、60同步路径/两Bash及README命令语法通过。定向5项及完整19项历史保留在本版报告runs。
实际双进程Gloo以不等token/空micro独立手算验证N3/U9、preclip3.4及一次clip更新，并运行真实小模型完整一轮/尾批空rank及step1中断至step2恢复：全部模型/AdamW/scheduler/cursor/各rank RNG逐值相同、max_abs0。新增普通CE以单一原标签对照全词表logsumexp和全部梯度，gold文本等价槽不合并；叠加LoRA用独立W+2BA_primary+2BA_pass2输出和全部梯度对照，base只调用一次，pass2 B0等价primary。未运行远程生产权重/CUDA/NCCL/GPU作业。
