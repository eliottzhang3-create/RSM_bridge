# Eureka S2：L9～L15 attention两次＋L18～L26 Options＋Answer两遍

独立路线`eureka_s2_l9_15attn2_l18_26x2_options_answer`。从已交付的Eureka答案区循环路线复制隔离，只将L18～L26第二遍范围扩展到Options＋Answer，其他训练设置和参数保持；修改前LF摘要见`parent_sources.json`。
本地Windows只维护核心代码，用户经GitHub同步至远程Linux；生产权重、封存S2、原音频及GPU运行均在远程。原基线和其他训练/评测不修改。

## 执行顺序与循环区间

层号从1开始，含端点：

| 层 | 首次处理 | 额外处理 |
|---|---|---|
| L1～L8 | 完整序列，正常attention/FFN | 无 |
| L9～L15 | 完整主attention | 仅选项起点之后第二attention，随后完整序列一次FFN |
| L16～L17 | 完整序列，正常attention/FFN | 无 |
| L18～L26 | 先完整走完九层主attention/FFN | delta重入后，再走九层，首个选项起的全部Suffix |
| L27～L28 | 重组后完整序列，正常attention/FFN | 无 |

共有28物理层、37次block/FFN、44次attention、一次final norm。L9～15不属于后面的大圈。
“两次”均指首次执行＋一次重复，不是额外循环两次。原Qwen3隐藏维2048、MLP6144、16:8GQA/head_dim128、Q/K norm、RoPE、151936输出头及embedding绑定均保持。

L9～L15：

```text
Z = X + Attention_primary(input_norm(X))
Z2_R = Z_R + sigmoid(inner_logit_layer) * Attention_inner(input_norm(Z_R), MAIN Prefix KV)
Z2 = concat(Z_prefix, Z2_R)
Y = Z2 + FFN_primary(post_attention_norm(Z2))
```

R从第一个选项起，包含选项、原生user/assistant衔接标记、空think前缀及答案/EOS。
音频和问题只跳过第二attention，仍正常执行主attention及完整FFN。Prefix KV是本物理层首次MAIN的Q/K norm、RoPE之后的KV。
七层各有独立[1,1,2048]门控，logit初始化-2，有效sigmoid约0.1192029。
门控乘o_proj后的裸attention分支，再加一次残差；两次attention之间不插FFN。

L18～L26：

```text
S = 首个选项token起的Options + 原生模板衔接/读出位 + 完整答案 + EOS
U1 = L17出口的S
Y1 = 第一遍L18～L26出口的S
Delta = Y1-U1
U2 = U1 + sigmoid(beta) * RMSNorm(W*Delta) + e
Y2 = 第二遍L18～L26(U2, 每层首次MAIN的音频/Question Prefix KV)
core_exit = concat(第一遍L26出口的音频/Question Prefix, Y2)
```

本版从首个选项token开始第二遍，包含Options、全部原生模板衔接、首答案预测位和完整答案/EOS。仅首选项之前的音频/Question KV只读复用；Options及答案KV在第二遍重算。监督仍只对完整答案/EOS，Options、模板和前缀读出位均label=-100，不增加或删除输入token。
W为2048×2048无bias单位矩阵初始化，新增RMSNorm gamma1/eps1e-5，逐通道beta logit0/effective0.5，e0。只有第二遍一份beta/e，没有第三遍或出口混合门控。
每层重复的attention和FFN均使用独立outer_g2 LoRA。结束用首遍L26的Prefix出口与第二遍Options＋Answer出口拼回，L27～28再处理完整序列。

## KV与梯度

固定KV指本次forward内只读复用，**不detach、不停止梯度**。
CaptureSlot只接收一次native KV update，PrefixKV绑定物理层、边界和shape；clone保留梯度并隔离首遍完整KV存储。
第二次仅拼“本层首次Prefix KV＋本次新算Suffix KV”，总宽始终原L，不能混入首遍Options或答案KV、跨层KV或重复append。
inner与outer现在都固定首个选项之前的Prefix；各自仍只使用本物理层首次MAIN的KV，不能借用其他层。answer_start只用于监督/诊断，不决定outer范围。
全部路径沿用相同原全局位置，RoPE不按遍数偏移。矩形标准因果mask按真实query起点构造，不使用错误的局部左上角因果对齐。
KV容器只存在局部调用内，不挂在模型或checkpoint中，不跨microbatch/样本保存。

## LoRA、冻结和初始化可比性

初始化固定当前发布的`/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`，即cslys1999/Eureka-Audio-Instruct。
所有原始参数冻结且原模块eval：Whisper、整个音频MoE路由/experts/末端投影、原28层矩阵和norm、embedding/绑定head和final norm。
仅冻结前端使用no_grad；所有主/重复decoder路径、Prefix KV及重入都参与反向。

| 路径 | 投影 | r / alpha / dropout |
|---|---|---|
| 全28层primary | q/k/v/o/gate/up/down | 16 / 32 / 0 |
| L9～L15 inner | q/k/v/o | 16 / 32 / .05 |
| L18～L26 outer_g2 | q/k/v/o/gate/up/down | 16 / 32 / .05 |

每条路径为Base＋当前唯一bank，不能把primary和repeat增量同时叠加。A Kaiming、B0。
先按Eureka单遍基线顺序创建全部primary，再在fork CPU RNG中初始化新增bank和重入模块；primary A/B、原state和安装后CPU RNG与基线逐值对齐。
新增参数：primary17432576＋outer5603328＋inner1605632＋W/RMS/beta/e4200448＋inner gates14336＝**28856320**。
初始化时非零sigmoid门控及额外计算已改变输出，不能要求启用循环后等于单遍；关闭extra_paths的对照必须与原生primary单遍一致。
本方案相对基线同时增加计算和参数，属于完整方法比较，不单独归因于某一循环模块。

## 原生S2输入与边界

只读复用封存`data/Mizar/s2_samsone_paths_filtered_v2`的原样本集合、input/answer/choices及sample_key原录音映射，不补行、不重写题面。
原Eureka音频在user文本之前，原tokenizer/chat template且enable_thinking=False，完整答案和一次EOS151645作为teacher forcing目标。
音频/user/原生模板/空think前缀及最后读出token均label=-100；只有实际完整答案/EOS计算CE。
不添加eval专用reply-only句，不沿用Samsone小写/ASCII、30秒/audio50/500token规则。

选项切点从S2独立question字段的词边界和完整原生after-audio文本offset mapping确定，不搜索题中任意“a)”；允许BPE自带的前导空白，但不能吞入问题正文。
offset分词ID必须与完整native encode完全相同，不独立分词Question/Options后拼接，避免改变BPE。
答案切点为first supervised token−1，基于实际音频展开后的原生generation prefix；不是用gold文本搜索决定。
原生SoundFile FP32→mono/16k→pad1280→NumPy mel128→chunk3000完整录音。每条loader独立NativeInputs防线程audio_info串样本。
micro固定1，无padding；超过原32768上下文明确带样本/path失败，不静默截断。输出head仅计算受监督前驱位置，按64位置分块，每个位置仍完整151936词表、FP32 CE。

## 训练配方与恢复

与Eureka单遍基线相同：8×pdgpu-3090、64CPU/256G/单节点，原镜像`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，Eureka环境/Transformers4.57.6。
BF16前向及低秩投影，新增参数/梯度/AdamW moments FP32；norm/门控/重入残差累积/CE FP32、残差回BF16。原Whisper/Qwen3均SDPA。
2epochs、seed1234、每卡micro1×GA4×8＝GBS32；firstLR1e-6→ceil5% warmup至1e-4→cosine至最后1e-5。
矩阵WD.01，新增norm/beta/e/inner gates WD0，两组同LR。AdamW(.9,.999)/eps1e-8、归约后新增参数clip norm1。
无GradScaler/TF32、外部KV cache或activation checkpoint；内部KV仅为上述循环的一次可微计算。
每轮精确shuffle，无补样、无丢尾；micro答案token均值→实际GA均值→活跃rank均值。
实际N来自seal；N272824时每轮8526步，总17052、warmup853、尾24各rank GA3，半轮保存4263/8526/12789/17052，keep4。

schema4保存完整原/新增模型state、独立bank、W/norm/gates/e、具名AdamW/moments、调度游标、各rank RNG及代码/数据/模型/环境合同。
仅同路线同合同原outer root最新完整未完成checkpoint可以恢复；拒绝旧schema3答案区循环、schema2单遍/schema1循环、错shape/bank/gate/LR/冻结值/tie/optimizer。
输出flock独占，恢复metrics先备份后回退到durable checkpoint，逐轮核对样本覆盖，最终原state保持和完整checkpoint重读一致才TRAINING_PASS。
默认共享存储读取；可选`--audio-read-mode stage`后台去重原字节复制，tmpfs须原文件总量+64GiB余量，完成后更新边界切换，退出仅清理owner token匹配的新目录。
CPU检查全库seal/stat/原生tokens及完整模型，不预解码全库音频；计算节点复核并按每个来源跑真实输入/轨迹探针。

## 同步、提交与查看结果

本地仓库根审阅后执行：

```powershell
git add --pathspec-from-file=code/RSmol/eureka_s2_l9_15attn2_l18_26x2_options_answer/sync_files.txt
git diff --cached --stat
git commit -m "Expand Eureka outer recurrence to options and answer"
git push
```

远程正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh
```

脚本自动激活Eureka，先CUDA隐藏的CPU准入，通过后只提交一次vc，计算节点torchrun8。
纯预览或仅CPU预检：

```bash
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh --check-args
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh --preflight-only
```

默认输出：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_l9_15attn2_l18_26x2_options_answer_bf16_2epochs_gbs32_8gpu3090_v1/formal_<timestamp>/formal`。
日志：`code/RSmol/log/eureka_s2_l9_15attn2_l18_26x2_options_answer/`。metrics含loss、分组LR、梯度、更新耗时、rank0峰值显存和inner/beta/RMS诊断。
恢复时填写原outer root下最新完整checkpoint，入口自动定位原root：

```bash
bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_l9_15attn2_l18_26x2_options_answer_bf16_2epochs_gbs32_8gpu3090_v1/formal_TIMESTAMP/formal/checkpoints/model--step-4263.ckpt
```

当前交付训练；后续生成评测需要schema4与Options＋Answer范围的专用恢复/生成cache，不能直接套用旧原生或单遍评测入口。
未运行远程生产权重/CUDA/NCCL/3090；真实显存、吞吐和收敛以计算节点日志为准，不据本地CPU测试声明。

## 离线验证

`tests/validate_eureka_hybrid_options_answer.py`使用已有本地CPU隔离依赖，无安装联网；报告为`audit_reports/eureka_hybrid_options_answer_validation.json`。
真实小Qwen3-28/Whisper2/MoE、完整Eureka tokenizer/template及WAV；S2/生产资产准入为显式小夹具，CPU音频ABI适配不进入生产。
验证完整原生token/两个边界/监督、primary初始化和CPU RNG、独立有效矩阵QKV/原QK norm/RoPE/因果softmax/FFN/门控/重入输出和全部梯度、KV来源/非detach梯度/只读长度/无未来泄漏。
生产尺寸库存用meta，另测实际2048/6144/16:8GQA的循环路径BF16反向；两实际Gloo进程运行trainer两轮，对照连续与轮内/轮边界恢复的完整模型/AdamW/调度/各rank RNG。
提交链用显式vc/conda/torchrun夹具，验证CPU失败零提交、一次8×3090资源、torchrun8和空格路径。

本版本地离线CPU完整验证21/21通过、0skip，主体117.755秒，含验证入口125.960秒；源码身份`f26484e7043bd8e2e96bfeb05f7493d027c76012e5859eb3f61fdc6d9985edad`。
新增独立对照确认第二遍覆盖Options区、仅保留首选项之前KV，移动答案监督边界不会改变循环范围；旧/新路线初始全部state、CPU RNG和其余recipe逐项保持。
旧答案区版的checkpoint不可作为本版resume，需从原发布Eureka开始新训练。生产权重/CUDA/NCCL/3090尚未运行。
