# Eureka Instruct S2：单遍 LoRA 基线，8×3090

本地Windows维护代码，经GitHub同步到远程Linux；生产模型、数据、音频和训练产物在远程。
2026-12-13按用户要求原地改为**1 epoch**，模型/普通CE/优化器/输入和资源保持。
独立路线 `eureka_s2_singlepass_lora_baseline`，复用并隔离Eureka既有原生数据/BF16/DDP/完整恢复基础。
LoRA配置参考Samsone singlepass baseline；按用户确认，**Eureka整个原音频MoE adaptor冻结**。
既有循环训练、推理、eval和Samsone源码不修改，复制前来源LF摘要见`parent_sources.json`。

## 模型与训练范围

初始化：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`，发布的 **cslys1999/Eureka-Audio-Instruct**。
严格加载完整权重、配置、tokenizer/mel资源及绑定embedding/head，不从循环checkpoint改装或继续训练。

```text
冻结原Whisper → 冻结原audio MoE adaptor → 原生audio/text embedding
 → L1 → L2 → … → L28（全部七投影 primary LoRA）
 → 原final norm → 原LM head → 完整答案/EOS CE
```

保留完整28层Qwen3、hidden2048、MLP6144、16:8 GQA/head_dim128、原Q/K norm、RoPE、151936词表及embedding/head绑定。
每层七目标q/k/v/o/gate/up/down，rank16/alpha32/scale2/dropout0；A Kaiming、B0。
196个LoRA模块、392个A/B参数张量，**可训练17432576参数**。所有原始参数冻结，包括原Whisper、MoE路由/8experts/末端投影、decoder矩阵和全部norm、embedding/head。
原模块保持eval，只有新增LoRA处于训练状态；音频前端no_grad，**28层decoder全部保留反向图**。

原生HF Qwen3负责逐层数学、SDPA mask选择和RoPE；单遍适配只增加输入检查、LoRA包装和临时轨迹观察。
每次forward精确28次block、一次final norm。无循环调度、Entry、Mixer、pass/rem表、prefix KV复用或decoder detach。
关闭LoRA可在同模型中对照原单遍；初始化B0应与原生模型一致。观察hooks在异常和成功路径均清理。
新增A固定CPU初始化顺序，CPU准入和各GPU rank seed1234一致；不复制Samsone用于匹配其循环版RNG的临时随机数消耗。

## 固定配方

| 项目 | 配置 |
|---|---|
| 资源 | 单节点8×pdgpu-3090、64CPU、256G内存 |
| 容器 | docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 |
| 环境 | conda Eureka、Transformers4.57.6，保留现有Torch/CUDA环境 |
| 数据 | data/Mizar/s2_samsone_paths_filtered_v2原封存S2 |
| Epochs / seed | 1 / 1234 |
| Batch | 每卡micro1 × GA4 × 8卡 = GBS32 |
| 前向 | BF16 autocast，原底座BF16；Whisper/Qwen3均SDPA |
| 可训练master/梯度/moments | FP32 |
| 学习率 | first1e-6 → ceil5% warmup到1e-4 → cosine到最后1e-5 |
| 优化器 | AdamW (.9,.999)、eps1e-8、LoRA矩阵WD.01，唯一参数组 |
| Clip | DDP归约后LoRA global norm1 |
| 其他 | 无GradScaler/TF32/KV cache/activation checkpoint |

没有音频/projector学习率组。原Samsone同时训练projector，用户明确本Eureka路线仅训练LLM LoRA。
这是全层七投影的标准单遍LoRA基线，与此前Eureka LoopQwen的六目标/部分层/不同学习率有差别，不是仅移除循环的单因素消融。

每轮精确shuffle，不补齐重复行、不丢尾批。N以实际seal为准；N272824时8526更新/轮、总8526，warmup427，尾24条各rank实际GA3。
半轮/末轮保存点4263/8526，keep4。micro内答案token均值，再对实际GA和活跃rank平均。
首版不宣称3090显存已实测；计算节点记录峰值显存和更新耗时，超context/非finite明确失败，不静默截断或跳过样本。

## 原生Eureka输入

严格验证原S2封存manifest、原始input/answer/选项、sample_key到原录音映射及stat；不改变样本集合。
重新建立本路线索引，使用原Eureka tokenizer/chat template，**enable_thinking=False**。
user音频在前、题目选项文本在后，保持S2原字符串和完整答案，如`a) Car`，不追加eval专用reply-only句。
teacher forcing从与原生推理相同的generation prefix后续接完整答案和一次EOS151645。
音频/user/模板/空think前缀全部label=-100，只有完整答案+EOS参与shifted CE。

保留SoundFile FP32→原生mono/16k重采样→pad1280→NumPy mel128→chunk3000的完整录音处理。
没有Samsone小写/ASCII清洗、30秒裁剪、audio50或500token限制。每条一个独立NativeInputs实例，避免loader线程共享audio_info。
micro固定1；显式2D有效mask、原HF causal mask/position IDs，超过原32768上下文带sample/path失败。
输出head仅计算受监督前驱位置，按64位置分块；每个位置仍计算完整151936词表，FP32 CE与完整masked shifted CE等价。

## 提交和恢复

本地仓库根审阅后自行同步：

```powershell
git add --pathspec-from-file=code/RSmol/eureka_s2_singlepass_lora_baseline/sync_files.txt
git diff --cached --stat
git commit -m "Set Eureka single-pass LoRA baseline to one epoch"
git push
```

远程登录节点，首次正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh
```

入口激活Eureka，CUDA隐藏后先执行CPU完整模型/数据/索引准入，通过后只提交一次vc。
计算节点torchrun8、NCCL/DDP，每卡完整模型和LoRA。CPU只查metadata/stat和token，不预解码全库音频。
生产GPU启动还会复核代码/数据/环境/完整权重并对每个来源运行真实原生输入和单遍轨迹探针。

纯预览或仅CPU预检，不提交GPU：

```bash
bash code/RSmol/run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh --check-args
bash code/RSmol/run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh --preflight-only
```

默认从共享存储读取原始录音。`--audio-read-mode stage`可启用原字节去重后台复制到作业独占tmpfs；复制全部完成后在更新边界切换。
stage须有全部唯一原始文件大小加64GiB余量；退出清理严格验证独立前缀和owner token。shared模式不依赖tmpfs容量。
原镜像、环境和GPU资源由既有vc机制管理，不在登录节点配置或检测物理GPU。

默认输出根为：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_singlepass_lora_baseline_bf16_1epoch_gbs32_8gpu3090_v1/formal_<timestamp>/formal`。
入口打印config/output/log；日志位于`code/RSmol/log/eureka_s2_singlepass_lora_baseline/`。
metrics记录loss、实际LR、梯度范数、更新耗时、rank0峰值显存及定期单遍有效token RMS。

完整恢复，填写原outer root下最新完整未完成checkpoint；自动定位原outer root：

```bash
bash code/RSmol/run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_singlepass_lora_baseline_bf16_1epoch_gbs32_8gpu3090_v1/formal_TIMESTAMP/formal/checkpoints/model--step-4263.ckpt
```

schema2独立checkpoint保存完整原模型/LoRA A/B、具名AdamW和FP32 moments、scheduler游标、各rank Python/NumPy/Torch/CUDA RNG及代码/模型/数据/环境合同。
本版使用独立1epoch输出根；旧2epochs checkpoint因route/recipe/调度合同不同而拒绝，首次从原发布模型新训练。
拒绝旧循环schema/route、不同配方、缺/额外参数、原冻结值/绑定别名被修改、坏moments/LR/游标及较旧checkpoint覆盖已有较新checkpoint。
输出根flock独占；新任务拒绝覆盖已有formal目录，恢复metrics先备份再回退到durable checkpoint。
一轮完整覆盖、冻结状态一致、最终完整checkpoint重读通过，才写training_report PASS并输出TRAINING_PASS。

## 验证边界

离线CPU验证：`tests/validate_eureka_singlepass_lora.py`，本版报告`audit_reports/eureka_singlepass_lora_1epoch_validation.json`。
真实小Qwen3-28/Whisper2/MoE、完整Eureka tokenizer/template及真实WAV；S2和生产资产准入为显式小夹具。
检查生产维度meta库存、B0原生等价、学习后LoRA有效矩阵合并与全部梯度、BF16反向/冻结、完整监督、尾批和完整恢复。
两个实际CPU Gloo进程运行本训练器，比较一轮连续与半轮中断恢复的模型/AdamW/调度与各rank RNG。
真实Bash链以显式vc/torchrun/conda夹具验证资源、预检失败零提交、8rank和含空格路径，不向服务器提交。
CPU torchaudio ABI适配仅测试使用，不进入生产源码。生产权重、CUDA/NCCL和3090显存/吞吐/收敛需远程验证。
当前交付训练实现；既有eval尚无本schema2加载入口，后续需恢复这条单遍LoRA结构后评测，原28层KV结构可保留。

历史2epochs版本（报告eureka_singlepass_lora_validation.json）：2026-12-10最终完整13/13离线CPU检查通过、0skip，约85秒。两个恢复位置的最终模型/AdamW逐tensor相同、max_abs0，调度/游标和每rank RNG一致。14份源码Python3.10语法、两Bash入口及README命令语法、58同步路径和80份原来源保持检查通过。生产CUDA/NCCL/3090尚未运行。

2026-12-13本版1epoch完整离线CPU **13/13通过、0skip**，主体81.308秒/含交付检查90.269秒，源码身份`66c43b927b5ce6be4ecef05ae508d18319d9342e4c2ccbe68a0e9bb35c10fc41`。包含实际双进程Gloo的一轮/尾批空rank和半轮中断后完整模型/AdamW/调度/各rank RNG逐值恢复、与新Eureka循环版相同1epoch日程逐update比较、Bash预览epochs1/独立输出和8卡资源验证。adapter/model/data/decoder/checkpoint/preflight/staging七份实现保持原字节内容（LF规范化）。未提交远程GPU或加载生产权重。
