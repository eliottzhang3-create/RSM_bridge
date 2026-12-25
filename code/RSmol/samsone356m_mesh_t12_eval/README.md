# Samsone356M T2 Loop2 LoRA / T1 Whisper-last1：八项评测

Windows本地仅修改核心代码，经用户GitHub同步远程Linux；权重、数据和GPU任务在远程。新增隔离包，旧训练、旧评测、vendor及原数据工具保持。

| key | schema | formal | 架构 | 任务 |
|---|---:|---|---|---|
| t2_loop2_lora_r8 | 510 | formal_20261225_170828910856176 | MeSH L14–28两遍、5槽，第二遍Core LoRA-r8 | MMAU/MMAR/ADQA/Pro MCQ |
| t1_whisper_last1 | 509 | formal_20261225_170217153899744 | MeSH L14–28两遍、5槽，Whisper block3已训练 | MMAU/MMAR/ADQA/Pro MCQ |

精确checkpoint：

- `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_t2_loop2_lora_r8_5slot_fp32_2epochs_gbs128_v1/formal_20261225_170828910856176/formal/checkpoints/model--step-4264.ckpt`
- `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_t1_whisper_last1_5slot_fp32_2epochs_gbs128_v1/formal_20261225_170217153899744/formal/checkpoints/model--step-4264.ckpt`

## 严格恢复与推理

两者直接从发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 开始，SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。保留发布文件用于原生构造和真正冻结部分的参照。完整两epoch、E1原序/E2 uniform24含恒等、seed1234、N272824、每轮2132/总4264、cursor[2,0]；不是Joint4 phase2/local0，不依赖旧214或495模型。contracts.json封存各自producer recipe/code/原始geometry/scheduler。只严格恢复最终完整state，不创建optimizer、不恢复RNG或执行训练重排。

T2严格安装自身MeSH和105个Loop2Linear，加载已学基础W及210个A/B张量；r8/alpha16/scale2/drop0，只在第二遍Core所有序列位置启用。第一遍保持关闭，退出和异常均关闭，绝不全局merge。每生成forward核False×105→True×105。独立47层列表槽参考用functional_call构造第二遍有效W+2BA，避免复用生产LoRA context作为自证。

T1按自身trainable_name恢复Whisper零基layers.3全部参数及内部Norm。卷积/位置/blocks0–2/输出LayerNorm/pooler/SEP/绑定embedding-head保持发布冻结值。加载后所有模块eval、无梯度、FP32。音频encoder完整指纹与raw1500/native50输出逐题记录；两个模型不共享编码输出或P1/prefix缓存。跨模型仅核原编码音频、处理后波形、frontend输入特征、prompt/GT/原选项/scorer一致，不要求已学encoder或prefix相同。

每checkpoint MMAU test-mini1000、MMAR1000、ADQA完整3000 v3、MMAU-Pro纯MCQ4592，共9592；合计19184，八个独立任务。MMAU原Parquet物理序/文件优先与编码字节回退、MMAR原metadata序；保留成功native FP32输入参考 `outputs/RSmol/samsone134m_eval_fp32_v1/float32`，记录原cached与当前fullprefix差异。Pro原5305筛出4592/排除713/5039音频，manifest seal `ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42`，无需重新生成。沿MMAR原string_match和SHA/AST验证，生成文本/GT/choices原样评分，不抽字母；这是迁移MCQ评分，不是官方完整Pro，不需要NV-Embed/Qwen/NLTK。

FP32/batch1/seed1234/eval/inference_mode/noAMP-TF32/greedy1beam/max100/EOS0/noKV，每token完整prefix重算。原选项顺序、native normalization/BPE/answer cue/decode-strip、prefix+100≤8192，不500截断。SoundFile逐声道16k sinc→mono→每段前30秒/右补480000；1–3段原序一次batched Whisper/native50/P1及原SEP。首题、首双音频、首三音频核独立3步logits/argmax与观测开关完整生成parity。空答案计错，音频/执行失败停止续跑，不跳题缩分母。

输出独立为 `outputs/RSmol/samsone356m_mesh_t12_eval_fp32_v1/<key>/<精确formal>/step-4264/<task>`。锁、逐行fsync/checksum、断尾先备份、坏完整行拒绝、身份严格续跑；同入口重提只补后缀，完成重提不重复生成。

## 本地Git同步

仅用户执行Git写操作；清单包含本交付和封存的实际源码依赖，不含权重或数据。先审阅清单及暂存差异。

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_t12_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M T1 T2 eight evaluations"
git push
```

## 远程预览与CPU预检

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh all --preflight-only
```

check-args标准库零资产零vc；preflight-only完整CPU准入零vc。每次只加载一个checkpoint，两个模型顺序验证，四catalog共享只读；模型释放后才开始vc提交。模型失败只阻其四项，数据失败只阻对应任务，总体返回非零。实际提交也会先执行CPU预检。

## 提交方式互为替代，任选一种

一次全部八项：

```bash
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh all
```

按checkpoint各四项：

```bash
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t2_loop2_lora_r8
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t1_whisper_last1
```

逐项八条：

```bash
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t2_loop2_lora_r8-mmau
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t2_loop2_lora_r8-mmar
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t2_loop2_lora_r8-adqa
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t2_loop2_lora_r8-mmau_pro_mcq
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t1_whisper_last1-mmau
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t1_whisper_last1-mmar
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t1_whisper_last1-adqa
bash code/RSmol/run_samsone356m_mesh_t12_eval_3090.sh t1_whisper_last1-mmau_pro_mcq
```

每任务pdgpu-3090/1GPU/8CPU/32G/单节点、原镜像、mellow_c8204d8/Transformers4.54.1。保留容器CUDA隔离，仅一张实际可见GPU时使用cuda0。任务日志在 `code/RSmol/log/samsone356m_mesh_t12_eval/<key>/<task>/`。

## 完成后CPU汇总及单项复评分

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash samsone356m_mesh_t12_eval/run.sh summarize t2_loop2_lora_r8
bash samsone356m_mesh_t12_eval/run.sh summarize t1_whisper_last1
bash samsone356m_mesh_t12_eval/run.sh summarize all
bash samsone356m_mesh_t12_eval/run.sh score --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_t12_eval_fp32_v1/t2_loop2_lora_r8/formal_20261225_170828910856176/step-4264/mmau_pro_mcq
bash samsone356m_mesh_t12_eval/run.sh score --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_t12_eval_fp32_v1/t1_whisper_last1/formal_20261225_170217153899744/step-4264/mmau_pro_mcq
```

汇总/Pro及ADQA复评分只读生成结果，不加载模型或音频；MMAU/MMAR复评分还需原scorer文件。T1与T2是不同干预和参数/计算量，结果不宣称单因素因果对照。

## 本地验证范围

验证入口 `tests/validate_samsone356m_mesh_t12_eval.py`；报告 `audit_reports/samsone356m_mesh_t12_eval_validation.json`。微型native32、明确ToyWhisper及独立实际随机WhisperTiny、一次真实微型Adam更新后构造4264头部、WAV和全19184条生成结果夹具用于验证恢复/数学/流水线。真实权重、完整生产音频、CUDA/3090显存吞吐和准确率均需远程执行；本地不自动Git提交或真实vc提交。
