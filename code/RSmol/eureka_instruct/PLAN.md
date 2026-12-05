# Eureka-Audio-Instruct 接入调研与分阶段计划

2026-12-05评测题面更新：按用户要求，完整MMAU/MMAR在原问题/选项后追加“Reply only with the correct option's letter and exact text, without any explanation or discussion of other options.”。eval独立schema3及默认t512_reply_only_v1输出，保留原生生成/512预算和原官方scorer，旧结果不混用。该题面适配在eureka_eval/prompt.py，不改共享音频/模型或tracing/angular输入；实际命令见[eureka_eval/README.md](../eureka_eval/README.md)。

2026-12-05分析修复：用户远程MMAU/MMAR在合并prefill/capture/repeat检查失败。已修正Transformers4.57.6下None mask造成no-cache显式4D因果mask而cache prefill走is_causal的不同分派：分析统一全1二维mask，继续严格相等并保存具体失败项，默认输出独立v2。原输入manifest仍v1，推理/eval代码与prompt保持。说明见 [eureka_analysis/README.md](../eureka_analysis/README.md)；旧错误没有分项数值，尚不能断言远程唯一根因或GPU已修复通过。

2026-12-04分析实验更新：用户指定三项tracing及ReasonAQA5000 angular各用四张5090，现已隔离实现并通过本地针对性CPU验证，尚未提交生产GPU。设计见 [TRACING_ANGULAR_PLAN.md](TRACING_ANGULAR_PLAN.md)，实际交付和命令见 [eureka_analysis/README.md](../eureka_analysis/README.md)，取代下文暂按4×3090的建议；原生输入、同长静音、28层干预与29边界、单token候选和四进程资源以新实现为准。

2026-12-04预算更新：用户明确要求生成上限512，当前推理/eval默认改为512，独立输出t512_v2；下文初版100-token建议保留为设计历史，当前实际设置以eureka_eval/README.md为准。BF16/SDPA及原生输入/官方scorer保持。

日期：2026-12-03；2026-12-04更新：共享推理与eval已实现。用户远程诊断两项BF16默认/math均logit超差、三步top1/KV/RoPE正确、FP32 math严格1e-4通过（max约4～6e-5），支持低精度形状相关数值解释。现将BF16数值指标与结构/严格FP32联合验收分开，写入schema2/输出v2，保留原误差且不改实际BF16生成。CPU23/23通过、0skip；更新后的实际试跑及完整eval未完成。具体条件及命令见 [eureka_eval/README.md](../eureka_eval/README.md)，tracing/angular仍是后续计划。

用户确认的下载来源是 [cslys1999/Eureka-Audio-Instruct](https://huggingface.co/cslys1999/Eureka-Audio-Instruct)。本计划据此使用 Instruct 身份；Qwen3-1.7B-Base 是其文本初始化基座，不能把这份音频模型记为论文中的 Eureka-Audio-Base。远程目录名可以继续使用 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`。

继续采用本地 Windows 修改核心代码、GitHub 中转、远程 Linux 保存生产权重/数据/输出的流程。GPU 推理通过项目 `vc submit` wrapper，在分配节点执行。现有 Samsone、Mizar、Mellow 运行代码和结果保持独立。

当前推理与 eval 的具体实现方案见 [INFERENCE_EVAL_PLAN.md](INFERENCE_EVAL_PLAN.md)，其 SDPA 方案取代此前为沿用原生 FA2 而准备 CUDA Toolkit/外部 flash-attn 的配置路径。本文件保留模型调查及后续 tracing/angular 定义；本轮实现范围只规划推理和 MMAU/MMAR 完整 eval。

## 已阅读的项目参考

- `code/RSmol/samsone_stage1/environment.py` 的功能检查实现；后续第一阶段实现还须阅读 runtime.py、probe.py 与 submit.py。
- `code/RSmol/samsone356m_eval/README.md`、arguments.py，以及共享 `samsone_eval/arguments.py`。
- `code/RSmol/samsone356m_tracing/README.md`、runtime.py、inputs.py。
- `code/RSmol/samsone356m_angular/README.md`、runtime.py、metrics.py。
- 用户给出的 eval、angular 外层入口及当前 MMAR tracing 外层入口。

三个 356M tracing 的现存入口后缀均为 `_4gpu_3090.sh`；用户列出的旧 `_8gpu_3090.sh` 已不存在。计划借鉴它们的实验定义与工程组织，Eureka 的卡数由第一阶段实测和后续明确资源配置决定。

## 调研确认的 Eureka 特性

官方代码入口是 [Alittleegg/Eureka-Audio](https://github.com/Alittleegg/Eureka-Audio)。已阅读其 requirements.txt、pyproject.toml、infer.py、`eureka_infer/api/eureka.py` 和 `eureka_infer/utils/audio.py`。HF 模型目录内的两个自定义 Python 文件并不包含完整音频输入 API；需要另外同步这一推理包及其依赖、许可证与源码身份。

本机 `C:/Xlance/assets/Eureka` 恰有参考资产。本轮仅阅读配置、源码、tokenizer/template JSON、权重索引及 safetensors JSON 头，没有读取 tensor payload、构造生产模型或进行推理。这些本地检查不证明远程目录的内容完全一致。

本地下载缓存记录的 HF revision 为 `219761da53c9c6c5900a84a723d88ccc29db66d3`。后续远程核对实际文件；GitHub 推理包也需要独立固定 revision，不能把 HF revision 当作 GitHub revision。

| 项目 | 本地参考资产的事实 | 对接入的影响 |
|---|---|---|
| 文本模型 | Qwen3，28 层，hidden 2048，MLP 6144，16 attention heads / 8 KV heads，head_dim 128 | hooks、缓存和层号均按 Qwen3 实际结构实现 |
| 词表 | config.vocab_size=151936，本地完整 tokenizer 实测151676项 | 完整 logits 维度与候选有效 ID 分开检查，不裁成151676再归一化 |
| 音频编码器 | Whisper-large-v3 encoder，32 层，hidden 1280，128 mel bins | 不复用 Samsone Whisper-tiny 或其特征配置 |
| 对齐模块 | AudioNanoExpert：8 experts，默认 2 shared，6 routed 中取 top-4；四帧拼接为 5120 维输入 | 保留发布源码的实际计算，不按论文另写 MoE |
| 音频 token | 四个 encoder 帧合一，实际约 12.5 token/s | 不存在固定 50-token 音频前缀 |
| attention | 自定义构造器将 Qwen3 和 Whisper 两处写死为 FlashAttention 2，并将两个子模型转 BF16 | 外层传一个 SDPA 或 FP32 参数不足以改变内部路径 |
| 模板与停止 | tokenizer EOS 为 im_end 151645，PAD 为 endoftext 151643；官方 API 显式传入 tokenizer EOS | 不能照搬 Samsone 的 EOS=0，也不能仅信嵌套 LLM config 的 eos_token_id |
| 权重文件 | 索引 870 keys，两个分片；头部均 BF16，合计 6,329,746,444 payload bytes | 约 5.895 GiB 为磁盘 payload，不等于实际显存或独立参数数量 |

本地用于远程对照的小文件 SHA256：

```text
config.json
cbfdc3fa3178cd60d7b600af98e6e76c9cc86e89da8081d8b1306b5f1e9fab9e
modeling_eureka_audio.py
3555f385eebfff8df80dbd136e19402574894d50009a78f318065e4ddcfdbb6f
configuration_eureka_audio.py
d55260518ee6cca9491bff5b0f08cdfffbbdd582213419fbafd92a792700459c
chat_template.json
90c1b81f29e41b7642b0cc02c877a10c8bf6751a8d8fa1d16ac9a718cf1c3d86
model.safetensors.index.json
302ebd9a2e57b775cf6ec134da3914fcafb0195fa4b9e5fd6bf9d8271d33333f
```

发布索引中另有 `audio_embed`、`audio_head`、`audio_ffn_adaptor`、`audio_out_projection` 和顶层 `lm_head.weight`，而当前公开理解推理类没有构造这些同名模块。实际输出 head 位于 `backbone.lm_head`。首次加载须获取完整 loading_info，对未使用分支建立逐 key 解释；实际前向需要的 Whisper/MoE/Qwen3/head 不允许缺失、形状错误或随机补建。三个大矩阵 `backbone.model.embed_tokens.weight`、`backbone.lm_head.weight`、`lm_head.weight` 的头部形状均为 [151936,2048]，本轮未比较它们的 payload 值；应核对实际绑定及加载先后是否保留正确值，不能凭同形状认定三者相等。

官方 HF 源码还存在两个与后续适配直接相关的接口细节：CausalLM.forward 实际重新从 input_ids 构建 embeddings；generate 更新逻辑在首步后清除 mel。因此干预和 no-cache 对照需要截取真正送入 backbone 的多模态 embeddings，不能假设顶层 inputs_embeds 参数已生效，也不能把清除音频后的顶层无缓存重算当参考。

上述结构依据是 [固定 HF revision 的模型源码](https://huggingface.co/cslys1999/Eureka-Audio-Instruct/blob/219761da53c9c6c5900a84a723d88ccc29db66d3/modeling_eureka_audio.py) 与本地参考配置/索引。

## 第一阶段：独立环境与原生推理

先实现共享SDPA推理与小样本验证，取得远程真实结果后固定正式eval协议并运行；本轮规划覆盖推理和eval，tracing/angular留待后续。

环境已由用户通过 `conda create -n Eureka --clone mellow_c8204d8` 创建，实际前缀为 `/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/Eureka`；后续 wrapper 必须激活 `Eureka`。源环境不改。优先保留已验证的 Torch/CUDA 组合，并成对核对 torchaudio。官方 [requirements.txt](https://raw.githubusercontent.com/Alittleegg/Eureka-Audio/main/requirements.txt) 要求 Torch/torchaudio >=2.8、Transformers >=4.57、FlashAttention >=2.8；[pyproject.toml](https://raw.githubusercontent.com/Alittleegg/Eureka-Audio/main/pyproject.toml) 另列 soundfile、librosa、accelerate 等依赖，二者并非完整相同的安装清单。

用户回传 Python/processor 检查已通过：Python 3.10.20、torch/torchaudio 2.11.0+cu128、torchvision 0.26.0+cu128、CXX11 ABI=True；Transformers 4.57.6、tokenizers 0.22.2、huggingface-hub 0.36.2、loguru 0.7.3、qwen-vl-utils 0.0.14、ninja 1.13.2。Qwen3ForCausalLM 与 Qwen3OmniMoeProcessor 可导入，processor 能离线读取远程 Eureka 目录，tokenizer 大小151676、EOS151645、PAD151643、audio_start/end/pad 分别151669/151670/151675。图像处理器 fast 默认值提示不是本次音频检查失败；这里只确认 Python/processor，不代表 FlashAttention、音频解码、模型加载或 GPU 推理通过。

此前检查官方 FA2 v2.8.3/post1/post2 发布资产未发现 Torch2.11 wheel。用户已通过既有 vc submit 容器回传工具链 inventory：glibc2.31、/usr/bin/gcc 和 g++ 均9.4.0、ninja1.13.2；Torch2.11.0+cu128/ABI=True 可导入，但无 nvcc、CUDA_HOME/CC/CXX 未设置。登录节点为glibc2.28/GCC8.5，与容器不同。随后用户明确改为SDPA，此路线无需为外部FA2准备Toolkit或构建wheel；未确认此前建议的Toolkit安装是否实际执行，不能记成已安装或要求卸载。TOOLCHAIN_INVENTORY_COMPLETE仅为工具链清点，不是SDPA/model推理PASS。

运行目标固定当前已检查的Transformers4.57.6与Torch2.11.0+cu128。新增隔离适配类，将原代码内Whisper与Qwen3两处硬编码后端都改为SDPA，并明确使用项目适配类加载远程资产，避免HF动态代码缓存重新加载原FA2类。仅在外层传SDPA参数不足够。保持原参数名、结构、BF16和生成路径；逐层核对实际attention配置，并在实际容器验证前向/cache。版本号与CPU processor通过不代替GPU推理证据。

SDPA通过现有Torch wheel运行；其内部可以选择PyTorch自带融合或数学kernel，不能把它误记为需要外部flash-attn包。仍按单张3090先验证实际显存、解码和吞吐，再跑完整eval。

官方音频工具用torchaudio.load。鉴于项目已有TorchCodec/FFmpeg容器故障记录，本轮明确选择隔离的SoundFile/libsndfile FP32解码，再沿用Eureka自身mono→重采样16k→padding→NumPy mel→分块顺序；不复用Samsone先逐声道重采样再mono/crop的整条管线。记录解码器与前处理身份，在实际容器验证；没有TorchCodec静默回退，也不声称任意编码后端严格等值。

本阶段按以下顺序交付：

1. CPU 资产检查：实际路径、两个分片/index 一致性、完整配置/tokenizer/template/mel filter、自定义源码及推理包依赖；读取头部审计 dtype/shape，缺文件明确列出。CPU 检查隐藏 CUDA，不跑全库音频。
2. 独立环境/资产检查入口与功能报告：imports、Qwen3/Qwen3OmniMoeProcessor、项目适配类、真实PCM解码和重采样、精确包版本；GPU节点再测CUDA BF16及Whisper/Qwen3实际SDPA路径。
3. 通过共享SDPA runtime在单卡运行少量真实音频：MMAR原序前5、MMAU原序前5，另覆盖较长音频与多声道/非16k输入。QA不添加ASR system prompt，保持官方完整输入和HF生成路径。
4. 保存原始回复、生成 IDs、实际 prompt IDs、音频 token 范围/长度、波形与 mel 身份、首步 logits、EOS/长度截断、每题 encoder 次数、耗时及峰值显存。正式数据的 GT 不进入模型输入。
5. 用同一SDPA模型比较官方输入/生成逻辑与eval调用的token/音频输入，追加只读hooks前后同形状前向对照，以及缓存增量与完整音频embeddings重算的数值对照。不依赖安装FA2作为验收前提，不声称已通过FA2对照。跨长度/kernel比较按独立参考与精度设计容差并记录误差，不能遇到失败任意放宽。

原 API 的关键行为：QA 无额外 system 消息、关闭 thinking、BF16、KV cache；CLI 用 greedy，API 默认却为采样，故调用必须显式指定 do_sample=False。API 的 repetition_penalty 默认1.05、默认生成上限512，也要显式记录，不能只写“greedy”。[官方 API](https://raw.githubusercontent.com/Alittleegg/Eureka-Audio/main/eureka_infer/api/eureka.py)

建议资源为 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，沿用项目容器后先检查可用性。模型明确放到单个已分配 GPU，不使用自动多卡拆分/CPU offload。此配置是计划，不是显存已测结论。推理故障停止并保存原始 traceback；不能把 ENVIRONMENT_READY、SUBMITTED 当成推理成功。

计划新增共享`eureka_audio/`、试跑`eureka_stage1/`及完整评测`eureka_eval/`，配套env/check-assets/infer/probe/submit能力、README、测试和同步清单。推理与eval共享同一套SDPA runtime。代码冻结后提供本地精确git文件清单、远程`git pull --ff-only`与实际提交命令；详细职责见INFERENCE_EVAL_PLAN.md，这些名称不是已交付可执行入口。

## 输入协议：后续三类实验共同的基础

官方 [音频工具](https://raw.githubusercontent.com/Alittleegg/Eureka-Audio/main/eureka_infer/utils/audio.py) 与本地模型代码表明：mono 后重采样16k，波形补到1280点倍数，以自带滤波器算mel并按3000帧分块。对长录音保持完整分块路径，不能直接照搬 Samsone 首30秒裁剪；超上下文或超资源明确失败，不默默裁掉音频或题目。有效音频 token 数为补齐后样本数/1280，边界情况由实际接口核对。

复用现有清单中的原题 ID、顺序、问题、选项、分类与原始音频引用。重新构建 Eureka 专属 manifest、完整模板和 tokenization；不复用 Samsone/Mizar 的 prompt IDs、answer cue、规范化/ASCII过滤、固定PAD/prefix或 hidden state。

QA 保留问题和原序选项的内容及大小写，使用 Eureka 自带 chat template、音频特殊标记和 assistant 生成起点。ReasonAQA 仍使用原固定5000池，不另抽5000。MMAU/MMAR 原1000分母、空槽和未映射GT政策继承原任务。

分析任务需在第一阶段核对“助手起点是否适合直接读选项字母”。建议 MCQ 分析显式要求仅答原标签字母，yes/no 分析要求仅答 yes/no；不包含 GT。该指令一经选定，tracing 与 angular 共用同一分析题面并冻结。完整生成 eval 则保留其原生QA题面；两种测量协议分别记录，不把自由生成准确率等同于候选likelihood准确率。

候选须核对完整上下文下的 tokenizer 边界、大小写及前导空白。若所有候选都是单普通token，采用完整输出词表 FP32 log_softmax 后读取、FP64 exp，不在候选内重归一化。若存在多token候选，则在实施前明确改为独立 sequence-likelihood 协议，不能只取首token冒充完整答案概率或直接混入旧单token RR。

本轮使用已有本地 tokenizers 实际加载完整 tokenizer.json，确认裸大写A…F为32…37、小写a…f为64…69、yes为9693、no为2152，均单token；带空格的yes/no则分别为9834/902。用自带Jinja模板渲染一条QA（关闭thinking）并检查assistant后缀，A/B/a/b/yes/no追加后均未改变既有prefix token边界。这只证明该参考模板实例的分词，不是GPU推理或正式5000题全部检查。正式manifest仍逐题核对上下文与候选；模型词表ID和Samsone完全独立。

官方API在decode前会过滤大于等于有效tokenizer词表数的生成ID。第一阶段须同时保留完整生成IDs及过滤计数，不能让原生文本decode掩盖未映射ID；分析的softmax分母仍遵循模型完整输出词表。

## 第二阶段：MMAU1000 与 MMAR1000 完整 eval

计划独立 `eureka_eval/`，复用原 benchmark 数据连接、原序/空槽处理、官方 scorer schema 和 fsync/partial备份/锁/恢复机制，模型接口改为 Eureka。跨模型输入审计比较原题和源音频内容；因模型原生前处理不同，不要求 prompt IDs、裁剪后的波形或多模态 embeddings 与 Samsone 相同。

每任务单张3090，BF16/SDPA，batch1，固定seed1234/TF32off、显式greedy及原生EOS/cache。建议正式第一版max_new_tokens=100，与参考脚本数字一致但tokenizer单位不同，不声称相同语义长度；试跑另以原生512检查截断，再在正式运行前固定上限。如果采用512，应单列新协议，不能在同一输出中途修改。repetition_penalty显式保留官方1.05，并记录它与Samsone默认策略的区别。

Samsone完整eval为FP32；Eureka第一版保留BF16并改为SDPA，属于同一benchmark上各模型既定推理协议的比较，不宣称是只更换权重的受控FP32消融。后续若要求统一FP32，另行明确所有模块dtype和数值合同，不在本阶段隐式改变。

生成原文直接交既有官方评分器；不把字母替换成选项正文，不清洗理由/think内容来提高分数，不丢空答案、不跳坏题。完整1000覆盖且官方评分分母正确才成功。同身份续跑补缺，完整生成后可CPU重评分；新模型/代码/环境/协议不混写旧结果。

## 第三阶段：三项 clean/silence activation tracing

计划独立 `eureka_tracing/`，任务为 MMAR1000、MMAU1000、原ReasonAQA5000中筛选500，分别提交。资源暂按现有356M分析的4×3090/32CPU/128G/1node规划，各rank完整独立模型、Gloo协调分片；卡数变化必须连同分片、manifest/output身份一起更新。

筛选仍为 clean正确、silence错误、Pclean(GT)>Psilence(GT)。MMAU/MMAR追踪全部合格题；ReasonAQA保持seed1234全局顺序取前500合格题后按原池排序，不足500保留证据并明确失败，不补抽或改为置信度排名。

Eureka的静音对照必须按每题实际录音长度制作同长零波形，保留相同补齐、mel分块、音频token数量及完整文本位置。零波形正常通过Whisper和MoE，不能直接清零音频embedding；静音特征不能仅按“同为30秒以下”共用，缓存须绑定有效长度及全部前处理合同。

在实际传入Qwen3的embedding边界保存clean/corrupt输入、mask及位置。使用token_type_ids==3确认音频占位；文本patch集合明确为其余有效位置，包括对话模板、音频边界符和assistant起点。每题记录具体位置列表，不假设文本只从某个固定offset开始。

28个实际文本block各从同一corrupt输入独立完整重跑，只恢复当前block输出的全部目标文本位置；音频位置仍为corrupt，不累计patch、不跳层。采集raw post-block、final RMSNorm前状态。首题与逐题末层controls检查capture无影响、文本h0不变、末层恢复到clean以及重放；不把HF已归一化的末hidden_state当作raw末block状态。

保留逐题RR=(Ppatch-Psilence)/(Pclean-Psilence)、无epsilon/clip、等题权mean、分位数/2000次整题bootstrap CI、原MMAU三组/MMAR四层级及gap敏感性。条件子集不当完整benchmark得分。

BF16文本状态每题为28*T_i*2048*2 bytes；T=256时约28MiB，500题约13.67GiB、1000题约27.34GiB，尚不含音频prefix与文件开销。建议筛选日志与大状态缓存分离，只为最终入选题保存/复用状态，逐题或有界窗口读取，避免把所有入选状态常驻每rank RAM。输出完整性与恢复依据仍需明确。

## 第四阶段：ReasonAQA5000 angular

计划独立 `eureka_angular/`，复用同一原始5000题和已冻结的Eureka分析输入，不读取tracing筛选500，不按答对/静音筛选。暂按4×3090，每卡1250题。

每题在最后一个有效输入token采集h0…h28共29个2048维原始边界：h0为L1实际输入，h28为L28输出/最终RMSNorm实际输入。只进行clean前向，候选正确性仅作次要分组。

保留逐题acos(clipped cosine)/pi再等题权mean、CPU FP64数值、完整29×29距离矩阵、28相邻层更新、span1…14、范数与相对更新。双向Kneedle沿用当前二次/convex/decreasing/S1/online及敏感性/2000次整题bootstrap，坐标映射改为28层；保留None、端点、空core和形状警示，不强制产生最佳循环区间。

5000×29×2048的合并FP32状态约1.106GiB，另有约0.553GiB BF16缓存。GPU只采集一次；CPU analyze/plot可在无权重/音频环境重算，独立统计目录保护旧结果。

## 交付顺序与验收边界

| 交付 | 下一阶段之前需要的证据 |
|---|---|
| 环境/SDPA推理 | 远程实际容器imports/解码及Whisper/Qwen3实际SDPA成功，明确加载库存与head，真实QA及较长音频成功，保存输入/生成/显存报告 |
| 完整eval | MMAU与MMAR各1000唯一终态，官方完整分母及评分报告，实际中断后补缺验证 |
| 三项tracing | 完整筛选覆盖与选题身份，28层独立patch/control及逐题恢复，RR矩阵/原分组统计 |
| angular | 全5000题、29边界、raw完整性、CPU复算与图表；拐点缺失也允许数值验收成功 |

本地验证使用明确的小模型/合成音频测试真实Qwen3/Whisper SDPA、embedding位置、输入与生成、权重校验和恢复；后续分析再增加静音/候选/统计测试。真实SDPA/BF16/生产权重/3090吞吐在远程验证。工程检查覆盖Python3.10、Bash真实参数链、GPU绑定、失败零提交、限定文件同步与Git diff。不会重跑无关历史全仓测试来替代目标验证。

当前计划范围为推理与eval，具体实现/验收见INFERENCE_EVAL_PLAN.md；tracing/angular保留本文件的后续定义。正式输入细节、环境完整锁定与资源余量需承接第一阶段真实报告。此文档不表示权重加载、GPU推理或完整评测已PASS。
