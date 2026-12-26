# Samsone356M L5–28 V2-A / T3 V2-A LoRA：八项评测

本地Windows只保存核心代码，用户通过GitHub同步至远程Linux；生产权重、数据与GPU执行在远程。本包隔离新增，不改旧训练/旧评测/vendor或数据工具。

| key | schema | Core与逻辑调用 | 初始化履历 |
|---|---:|---|---|
| l5_28_v2a_prep214 | 521 | 共享L5–28两遍，56次 | 发布模型→自身214准备→仅保留模型并重置训练状态→正式两轮4264 |
| t3_v2a_loop2_lora_r8 | 511 | 共享L14–28两遍，47次 | 原schema504 step214→V2-A＋第二遍LoRA→新两轮4264 |

## 精确checkpoint与只读依赖

L5目标：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214_5slot_fp32_prep214_2epochs_gbs128_v1/formal_20261225_170326608598490/formal/checkpoints/model--step-4264.ckpt
```

T3目标：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_t3_repool_v2a_loop2_lora_r8_5slot_fp32_2epochs_gbs128_init504_step214_v2/formal_20261225_170351914170810/formal/checkpoints/model--step-4264.ckpt
```

L5还需原发布 `models/Samsone/samsone_356m_model_bf16.ckpt`（SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`）及同一run准备终点：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214_5slot_fp32_prep214_2epochs_gbs128_v1/formal_20261225_170326608598490/preparation/checkpoints/model--step-214.ckpt
```

T3还需原504来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt
```

默认路径已全部写入。T3本地训练包/脚本保留历史v2b名称，实际是V2-A，依据新route/stage/recipe/code核验，拒绝旧511 V2-B、schema505来源和Joint4 phase2合同。T3构造不需额外加载发布文件；发布SHA作为原504祖先合同核对。

每个最终checkpoint都完整包含模型。额外文件仅用于严格构造与来源验证，不恢复优化器、scheduler、RNG或数据游标，不调用训练build、重建S2、准备或重置。weights_only＋CPU mmap、读前读后SHA、完整keys/shape/FP32/finite、绑定embedding/head、真正冻结值、11/12具名库存均核验。

L5要求progress formal4264/physical4478、cursor[2,0]和两轮nextLR；preparation_receipt核214文件bytes/SHA、原合同、prepare214头部与完整模型摘要、seed1234及三项resetTrue。标量gamma摘要先flatten再view。不能拿最终模型与214模型要求全值相等。允许单项--preparation-checkpoint指定字节相同副本，回执仍保留原run路径。

T3原504源核独立source_contract_504_step214.json、原四轮几何/phase1-local214、dataset seal、发布祖先、完整原模型/冻结摘要/11组库存；目标多出的键精确是3个V2-A向量与210个LoRA A/B，禁止宽泛strictFalse。完整继承已学P1/P2/Router/QK/Norm/gamma后最终4264覆盖全部权重；不重新复制P1→P2或重置Gate、gamma、LoRA。

## 架构与固定评测口径

两者32物理层、5槽6Router、一次FinalNorm。L5 Prelude1–4/Core5–28两遍/Coda29–32；T3 Prelude1–13/Core14–28两遍/Coda29–32。每完整forward独立重置memory。V2-A两包repool.py相同：一次冻结Whisper raw1500、原native50/P1，Question/选项正文QueryRMSNorm/QK4×32、局部30有效帧softmax、区域概率均值、动态融合与Window Gate、原raw Value；无V/O、无C相关性向量、无Whisper末层解冻。保原1500位置/padding/partial/空窗，delta=sigmoid(gamma)*g*(P2(Cnew)-P2(Cnative))只注入第二遍Audio，write1/read_final仍查询未注入原X2。P1/P2独立Parameter/storage，P1每题一次、P2每完整forward两次。

T3 LoRA仅第二遍L14–28七投影的105模块/210张量，r8/alpha16/scale2/drop0；基础W亦训练，最终W/A/B全部加载，不全局merge。每生成forward核False105→True105，结束与异常均inactive。L5禁止LoRA。相对发布新增参数L5 1493995、T3 3529195。

Query依据实际推理normalization和完整BPE归属：Question=-1/原选项正文slotID/标签格式cue/Audio/SEP及生成后缀=-2；不读GT、转录或训练重排。完整Prompt跨轮反馈，不声称Prompt内单遍严格前缀因果。独立参考分别56/47层列表槽、密集V2-A方程、T3第二遍functional_call有效W+2BA；首题/首双/首三核3步logits/argmax和观测开关完整生成parity。

每模型MMAU test-mini1000/MMAR1000/ADQA完整3000 v3/MMAU-Pro MCQ4592=9592；总19184、八任务。MMAU原Parquet物理序与文件优先/原编码字节回退，MMAR原metadata序；沿成功native FP32输入参考outputs/RSmol/samsone134m_eval_fp32_v1/float32，记录旧cached与当前fullprefix差异。Pro沿5305源/713排除/5039音频清单，seal `ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42`，无需重筛。原MMAR string_match SHA/AST、原生成文本/GT/全部choices，不抽字母，是迁移MCQ评分而非官方完整Pro，无NV-Embed/Qwen/NLTK。

FP32/batch1/seed1234/eval/inference_mode/greedy1beam/max100/EOS0/noAMP-TF32-KV，逐token完整prefix重算；原选项序/prefix+100≤8192/不500截断。SoundFile逐声道16k sinc→mono→每段前30秒/右补480000，1–3段原序一次batched encode/projector、原SEP。空/非法答案计错；音频/执行失败停止续跑，不跳题缩分母。共享只读catalog，不跨模型复用P1/prefix/hidden状态。

## GitHub同步

用户审阅清单与暂存差异后执行；助手不自动stage/commit/push。

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_v2a_l5_t3_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add L5 V2A and T3 V2A LoRA eight evaluations"
git push
```

## 远程预览、CPU准入与提交

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh all --preflight-only
```

check-args仅标准库/零资产/零vc；preflight-only完整CPU检查/零vc。实际提交也先CPU检查。一次仅加载一个模型，全部释放后才vc；四catalog共享（Pro编码音频约49GB SHA一次），模型失败只阻其四项、数据失败只阻对应task，总体非零。输出禁止落入目标/准备/来源run、数据、scorer及旧参考目录。

以下方式互为替代，不要重复提交。一次全部八项：

```bash
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh all
```

按模型各四项：

```bash
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh l5_28_v2a_prep214
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh t3_v2a_loop2_lora_r8
```

逐项八条：

```bash
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh l5_28_v2a_prep214-mmau
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh l5_28_v2a_prep214-mmar
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh l5_28_v2a_prep214-adqa
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh l5_28_v2a_prep214-mmau_pro_mcq
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh t3_v2a_loop2_lora_r8-mmau
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh t3_v2a_loop2_lora_r8-mmar
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh t3_v2a_loop2_lora_r8-adqa
bash code/RSmol/run_samsone356m_v2a_l5_t3_eval_3090.sh t3_v2a_loop2_lora_r8-mmau_pro_mcq
```

每任务pdgpu-3090/单GPU/8CPU/32G/单节点、原镜像、mellow_c8204d8/Transformers4.54.1。保留CUDA容器隔离，只一张实际可见GPU才用cuda0；L5额外计算不称等FLOPs，不自动降精度/改批次。

输出 `outputs/RSmol/samsone356m_v2a_l5_t3_eval_fp32_v1/<key>/<精确formal>/step-4264/<task>`，日志 `code/RSmol/log/samsone356m_v2a_l5_t3_eval/<key>/<task>/`。每模型/task独立锁/run_config、逐行fsync/checksum、断尾备份、坏完整行拒绝、严格身份续跑；同入口重提只补连续后缀，完成重提不生成。

## 完成后CPU汇总和Pro复评分

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash samsone356m_v2a_l5_t3_eval/run.sh summarize l5_28_v2a_prep214
bash samsone356m_v2a_l5_t3_eval/run.sh summarize t3_v2a_loop2_lora_r8
bash samsone356m_v2a_l5_t3_eval/run.sh summarize all
bash samsone356m_v2a_l5_t3_eval/run.sh score --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_v2a_l5_t3_eval_fp32_v1/l5_28_v2a_prep214/formal_20261225_170326608598490/step-4264/mmau_pro_mcq
bash samsone356m_v2a_l5_t3_eval/run.sh score --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_v2a_l5_t3_eval_fp32_v1/t3_v2a_loop2_lora_r8/formal_20261225_170351914170810/step-4264/mmau_pro_mcq
```

汇总/Pro和ADQA复评分只需生成结果、标准库和合同快照，无需模型权重或音频；MMAU/MMAR复评分还需原scorer文件。配对原输入/特征/冻结Whisper raw/native50/有效掩码/Query，不配对已学P1/前缀。不同Core范围、LoRA和214历史同时变化，不作同初始化单因素对照。

## 本地验证范围

tests/validate_samsone356m_v2a_l5_t3_eval.py保存历史失败/修正及完整CPU结果；tests/check_samsone356m_v2a_l5_t3_eval_delivery.py核交付。微型native32模型的实际更新与明确合成214/4264头部、ToyWhisper/WAV/真实BPE和全19184条结果夹具用于验证恢复、数学和流水线；不冒充生产214/4264训练或生产模型推理。真实权重/完整音频、CUDA/3090显存吞吐和准确率仍由远程运行验证，无自动远程访问或vc提交。
