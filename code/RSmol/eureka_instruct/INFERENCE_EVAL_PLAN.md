# Eureka-Audio-Instruct：SDPA 推理与完整 eval 实现计划

2026-12-05评测题面更新：完整MMAU/MMAR在原问题和原序选项之后换行追加用户指定句“Reply only with the correct option's letter and exact text, without any explanation or discussion of other options.”。实际eval protocol schema3、新目录t512_reply_only_v1、原始回复仍原官方scorer；原生输入/512上限和共享推理计算保持，旧结果保留。详见[eureka_eval/README.md](../eureka_eval/README.md)，下文旧无追加指令题面作为设计历史。

2026-12-04预算更新：用户要求正式生成上限512，CLI/protocol/runtime默认均改为512，正式重新评测使用 `run_eureka_eval_3090.sh all --max-new-tokens 512`，输出t512_v2且不复用t100行。下文最初建议100的部分属于历史设计，当前命令见eureka_eval/README.md。

日期：2026-12-03；2026-12-04更新：共享推理/eval已交付；用户远程两项诊断显示BF16不同形状logit超差但位置/KV/top1正确、FP32 math严格1e-4全部通过，已据此分离数值指标与缓存验收。v2保留旧BF16数值FAILED，须prefill/结构/有限值/top1及独立FP32控制全部通过才批准该首题，schema2与默认输出v2防止旧结果混用。CPU23/23通过、0skip，真实v2试跑及完整eval待运行。实际命令与边界见 [eureka_eval/README.md](../eureka_eval/README.md)。下文保留设计依据，推理/eval入口已交付。

用户已明确选择不使用 Hugging Face 的 `flash_attention_2` 后端。本轮实现范围为共享推理适配、单音频/小样本推理，以及 MMAU1000、MMAR1000 完整 eval。tracing、angular 和训练留待后续。

## 1. 已确认的运行基础

- 本地核心代码目录：`C:/Xlance/GZ_bridge/Recursive_SALM/RSM_bridge`。本地编辑后经 GitHub 同步到远程，权重、数据、输出保留在远程 Linux。
- 远程代码目录：`/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol`。
- 模型目录：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`，来源为 `cslys1999/Eureka-Audio-Instruct`。文本基座为 Qwen3-1.7B-Base，不把本 checkpoint 记作 Eureka-Audio-Base。
- conda 环境：`Eureka`，前缀 `/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/Eureka`。
- 用户已确认 Python3.10.20、Torch/torchaudio2.11.0+cu128、torchvision0.26.0+cu128、Transformers4.57.6、tokenizers0.22.2、hub0.36.2；processor 能离线读取模型目录。
- 既有作业容器：`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`。用户回传该容器 glibc2.31、GCC/G++9.4，Torch 可导入，但无 nvcc。SDPA 路线通过现有 Torch wheel 运行，无需为本路线构建外部 flash-attn。
- GPU 工作统一由 `vc submit` wrapper 在分配的计算节点执行。资源按每任务 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`、每题 batch1 规划，实际显存与吞吐由试跑确认。

## 2. 代码组织与改动边界

| 计划新增位置 | 职责 |
|---|---|
| `code/RSmol/eureka_audio/` | 共享模型构造/加载审计、音频前处理、模板输入、生成、环境与数据适配 |
| `code/RSmol/eureka_audio/upstream/` | 固定来源的官方配置/模型及所需推理工具源码，保留许可证、revision、原文摘要和适配差异 |
| `code/RSmol/eureka_stage1/` | CPU 环境/资产检查、任意单音频推理、MMAU/MMAR 小样本试跑、vc 提交 |
| `code/RSmol/eureka_eval/` | 完整1000题评测、Eureka结果校验与恢复、官方评分、CPU重评分 |
| `code/RSmol/run_eureka_infer_3090.sh` | 单音频或小样本推理的提交入口 |
| `code/RSmol/run_eureka_eval_3090.sh` | MMAU/MMAR/all 完整评测提交入口 |
| 路线 README、同步文件清单及目标测试 | 精确说明本地同步、远程运行、恢复、输出与验证范围 |

上表中的共享模块、推理/eval入口与配套文档已实现。复用现有数据/评分的通用能力，新增模型相关实现保持独立。现有Samsone/Mizar/Mellow文件、环境和结果不改。实现采用upstream原文＋继承覆盖两个构造方法，来源与适配差异见eureka_audio/ADAPTATION.md。

### SDPA 模型适配

将已固定的官方理解模型代码放在新路线中，通过显式本地类加载远程模型目录的配置与 safetensors。远程资产目录内原始 Python 文件保持原样；运行时明确使用项目适配类，避免 HF 动态代码缓存继续实例化原 FA2 类。

两处必要改动为 Whisper encoder 构造和 Qwen3 backbone 构造都选择 `sdpa`。配置中遗留的 FA2 字段也需在派生配置中明确处理，逐层核对实际执行 attention 的模块配置，不能只检查外层容器字段。实际前向保持 BF16，模型结构、参数名、音频 MoE 和权重映射保持发布实现。

这里的 `sdpa` 指 PyTorch SDPA 接口，其内部可选择 Torch wheel 已携带的融合或数学 kernel；它不依赖外部 `flash-attn` Python 包。记录请求后端、两类实际 attention 配置、Torch/CUDA/精度与 SDPA 设置，不把 kernel 可用性冒充已执行某个 kernel。

必要的 Transformers4.57.6 生成接口兼容修复要有独立差异说明和验证；不能在适配时顺便替换位置编码、mask、cache 或生成算法。

### 权重加载

CPU 预检读取配置、tokenizer/template、mel filter、分片索引和 safetensors 头部，检查两分片完整覆盖、shape/dtype 与源代码身份。实际 GPU 加载记录权重/配置/源码摘要与完整 loading_info，并检查实际前向参数的覆盖、有限值和绑定关系。

发布权重含当前理解类没有构造的音频生成分支，以及顶层 `lm_head.weight`；必须逐 key 建立可解释清单。实际使用的 Whisper、MoE、Qwen3 和 `backbone.lm_head` 不允许随机补建或形状不符。单独核对 embedding/head 的绑定别名及源权重关系，不凭三份矩阵同形状认定数值一致，不使用 `ignore_mismatched_sizes` 掩盖问题。

## 3. 输入与生成协议

### 音频

显式采用 SoundFile/libsndfile FP32 解码，支持本地文件与 parquet 编码 bytes，记录该解码适配及库版本。后续沿用 Eureka 官方处理顺序：mono → torchaudio重采样16k → 波形补到1280点倍数 → 自带 `mel_filters.npz` 与 NumPy log-Mel → 每3000帧分块。

保留完整录音，音频 token 数随实际长度变化，约12.5 token/s；不套用 Samsone 的首30秒、480000点或固定50 token。分块末尾保持官方 log-Mel padding 方式，不把 mel 补齐误写成普通零值。空音频、非finite数据、上下文超限和资源失败写明原因，停止并保留进度。

SoundFile 是明确选择的解码器，不尝试 TorchCodec/FFmpeg 后静默回退。对合成 PCM、真实多声道和不同采样率覆盖解码与前处理；可用的独立参考用于验证波形、mel、分块及音频占位数量，不宣称任意编码后端逐值等价。

### 问题、选项与模板

复用已有 fixed-order 题面构建规则，即原问题与 `a) ... b) ...` 原序选项；MMAR 的空槽和原编号保留。GT 只保留在元数据与评分通道，生成输入仅接收音频、问题和选项。

使用 Eureka 模型目录中的 chat template：user 消息内先音频再题面，`enable_thinking=False`，添加原生 assistant 生成起点。保持原问题和选项大小写，完整模板不经过 Samsone 的 lowercase/ASCII 处理，不追加 Samsone 的 ` answer: `。完整 eval 不增加只答字母的分析指令。

| 参数 | 推理与正式 eval 的第一版计划 |
|---|---|
| 模型精度 | BF16，eval/inference_mode |
| attention | Whisper 和 Qwen3 均为 SDPA |
| 每题 batch | 1 |
| 解码 | greedy，do_sample=False，num_beams=1 |
| KV cache | 显式 use_cache=True，每次正常生成只编码一次音频 |
| thinking | enable_thinking=False |
| seed / TF32 | seed1234 / TF32关闭 |
| EOS / PAD | tokenizer EOS151645 / PAD151643，首次EOS停止 |
| repetition_penalty | 显式1.05，沿用 Eureka API 默认 |
| 正式生成上限 | 建议100个 Eureka 新token，试跑后在正式启动前冻结 |

正式上限100与参考脚本数字一致，但两者 tokenizer 不同，不能宣称是相同语义长度。少量试跑另做原生512上限诊断并记录截断；若正式采用512，使用新协议/输出身份，不能中途改变上限或混用续跑数据。所有生效的 generation config 与显式覆盖项都保存。

原生解码会过滤 tokenizer 有效范围之外的生成ID。结果同时保存完整模型生成IDs、实际用于decode的IDs和过滤计数，保持官方 decode/skip_special_tokens 行为，不额外清洗文本或改写答案。模型 logits 仍是完整151936词表，不能裁成tokenizer151676项后重归一化；这两项大小都纳入校验。

Eureka BF16/SDPA 与原 Samsone FP32、音频前处理及模板不同；结果定位为相同 benchmark 上各模型既定推理协议的比较，不写成只更换权重的受控消融。

## 4. 第一批交付：推理与小样本验证

1. `--check-args` 预览解析后的绝对路径、协议、环境和 vc 参数；不导入 Torch、不读生产权重、不提交。
2. CPU preflight 验证现有环境、模型小文件/分片头、tokenizer/template、数据与官方 scorer；不进行全库音频解码或 CPU 完整模型构造。
3. 提供单个音频文件加问题的推理入口，使用同一套准备输入与生成实现。
4. 通过 vc 对 MMAU原序前5和MMAR原序前5试跑；另覆盖较长录音、多声道/非16k。语义答错不当作程序失败或换题理由。
5. 保存源音频/波形/mel身份、实际prompt IDs、音频位置/长度、完整生成IDs与原文、EOS或长度停止、耗时及峰值显存；少量诊断保留首步logits，避免全量保存大状态。
6. 核对两个子模型实际SDPA配置、每题正常生成的一次音频编码、缓存层数/长度/位置及有限logits。
7. 在真实小模型中对照 SDPA/eager 与不同输入长度，并验证完整重算和缓存增量；远程首批样本再对照实际多模态 embeddings 的完整重算与增量生成。公开 CausalLM.forward 会重建 embeddings，且生成首步后清除 mel，参考实现必须绕到真实 backbone 输入边界，不能把丢失音频的顶层重算当基准。
8. 有/无只读观察的同形状生成输入、IDs和文本应一致。缓存对照使用事先定义的 BF16 数值准则，保存误差与top1信息；不直接沿用 Samsone FP32 的1e-4阈值，也不因失败任意放宽。

小样本通过后，固定正式协议和输出身份，再运行两个完整 benchmark。CPU检查成功、提交成功和实际推理成功分别记录，不混写为同一种PASS。

## 5. 第二批交付：MMAU1000 / MMAR1000 eval

### 数据与评分

- MMAU：`/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAU_test_mini`；`mmau-test-mini.json`、`test_mini.parquet`、`test-mini-audios/`、`evaluation.py`。保持原1000个parquet物理行与官方ID映射，ID.wav优先、否则原编码bytes。
- MMAR：`/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAR`；`MMAR-meta.json`、`mmar-audio/`、`code/evaluation.py`。保持原1000个metadata顺序、原题ID、空选项槽和原编号。
- 复用已有数据连接/完整性审计与官方 scorer schema 的通用部分；逐题记录原问题、原序选项、原始录音引用和内容摘要。输入目录支持显式覆盖。
- 生成原文直接交原始官方 `evaluation.py`，保持其解释规则与分组统计；不把字母替换成选项正文、不额外提取/清洗答案。空答案保留在完整1000分母，系统异常停止后续跑。
- 参考 Samsone 结果的只读比对以同一批原题/原音频内容为对象；prompt IDs、前处理后波形与BF16设置是模型相关合同，分别记录。Eureka独立运行依赖原始benchmark与其官方评分器，参考报告比对作为单独功能。

### 恢复与结果身份

现有 `samsone_eval.storage.validate_generation` 写死 IDs<34111、EOS0和100-token规则，不能原样用于Eureka；其 journal 也直接调用该函数。新路线保留逐题fsync、锁、partial尾备份及恢复一致性机制，实现独立Eureka生成校验，按151936模型词表、实际EOS/PAD与冻结生成上限验证。共享评分模块若接口保持匹配可以只读复用，并记录其源码身份。

同一模型权重、适配源码、tokenizer/template、数据/音频、scorer、环境和协议才能续跑；逐题完整日志为真实进度依据，缺失progress可从已持久化raw重建，完整坏行或重复ID明确失败。模型/协议发生变化时使用新输出目录。恢复只补缺失题，完成后可CPU重评分，无需再申请GPU或加载权重。

建议默认输出根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_infer_bf16_sdpa_t100_v2/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t100_v2/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t100_v2/mmar/
```

每次独立试跑使用独立run子目录。正式各任务保存 `run_config.json`、`model_load_report.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、官方schema预测、`official_evaluation.txt`、`evaluation_report.json` 及失败traceback。记录空回答、截断、未映射token、耗时/峰值显存统计。

两项各提交一个单卡作业；`all` 分别提交并分别报告状态。每项恰好1000个唯一ID完成，官方scorer成功且报告1000分母后，才标记该项 eval PASS。输出保护也覆盖claim之前失败的报告，避免覆盖已有任务。

## 6. 验证与交付顺序

本地先完成有意义的目标验证：真实小Qwen3/Whisper的SDPA前向与缓存对照、前处理/长音频分块/占位数量、完整模板与EOS、权重缺失/别名审计、生成校验及断点恢复、合成1000题对原官方scorer的输入与分母检查、Bash/vc参数链。轻量夹具只能证明对应合同；生产权重、CUDA/BF16、音频后端与3090显存吞吐仍由远程真实结果证明。

交付按“共享SDPA适配与推理 → 本地目标验证 → 用户经GitHub同步并远程小样本推理 → 固定正式协议 → 完整eval”推进。两类入口共享同一个runtime，避免试跑和正式评测分叉。源码同步清单包含所有新增/只读依赖，不自动commit/push或提交作业。

## 7. 参考来源

- 原有工程依据：`samsone356m_eval/README.md`、`submit.py`、`run.sh`，`samsone_eval/data.py`、`scoring.py`、`storage.py`，`samsone_stage1/audio.py`、`dataset.py`，原MMAU/MMAR helper。
- Eureka 官方 [推理API](https://github.com/Alittleegg/Eureka-Audio/blob/main/eureka_infer/api/eureka.py) 与 [音频工具](https://github.com/Alittleegg/Eureka-Audio/blob/main/eureka_infer/utils/audio.py)。实现时另行锁定其实际revision，不把HF revision当作GitHub revision。
- 模型原始配置/源码/权重头部调查与固定HF revision，见同目录 `PLAN.md`。
- Transformers4.57.6 [Qwen3](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3/modeling_qwen3.py) 与 [Whisper](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/whisper/modeling_whisper.py) 支持SDPA；[SDPA适配实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/integrations/sdpa_attention.py)。
- [PyTorch2.11 SDPA说明](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html)。
