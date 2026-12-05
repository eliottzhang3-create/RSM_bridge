# Eureka Instruct S2：L9～L21 ×3，8×5090正式训练

本地只维护代码，经GitHub同步到远程Linux。权重、封存数据和训练产物均在远程。
本路线独立于既有Eureka推理/eval/tracing/angular以及全部Samsone训练路线。

## 固定配方

- 底座：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`，发布的 **Eureka-Audio-Instruct**。
- 数据：`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`。
  验证原封存manifest、原始S2问答/选项/答案与sample_key音频映射；不重建样本集合。
- 单节点8×`pdgpu-5090`，64CPU、256G内存，原容器
  `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，conda **Eureka**，Transformers **4.57.6**。
- 两个epochs，seed1234；每卡microbatch1、GA4、**GBS32**。每轮精确shuffle，不重复补齐、不丢尾批。
- Whisper与Qwen3均SDPA；底座BF16，新增参数/梯度/AdamW状态FP32；BF16 autocast覆盖原模型及新增低秩线性投影。
  RMSNorm/RMS匹配/门控融合FP32，残差转回BF16；CE以FP32累积。无GradScaler、TF32或KV cache。
- AdamW：betas(.9,.999)、eps1e-8；统一maxLR1e-4/minLR5e-6，ceil(5%总更新数) warmup后cosine。
  矩阵WD.01，新增norm/gate/pass-rem表WD0；只对新增参数clip global norm1。
- 首版关闭activation checkpoint，显式拒绝意外开启；尚无生产5090显存/吞吐实测。

实际N来自封存数据。N=272824时：8526更新/轮，总17052，warmup853；每轮尾批24条，各rank实际GA3。
保存于4263/8526/12789/17052更新。每个micro先对答案token取均值，再对实际GA和活跃rank平均。

## 架构与冻结

采用本地LoopQwen `looped_qwen38.py` 的 `gated_workspace`；来源见`loopedqwen_sources.json`，MIT见`LICENSE.LoopQwen`。
复用了Samsone路线的可训练PyTorch公式及DDP/完整恢复基础，复制前摘要见`parent_sources.json`。

```text
原生embedding → L1～L8 → anchor A
第一遍：原L9～L21，core LoRA OFF → M1
第二遍：Entry(A,M1) → 13×[Mixer(当前,M1) → 原block+共享core LoRA] → M2
第三遍：Entry(A,M2) → 同13×[Mixer(当前,M2) → 原block+共享core LoRA] → M3
原L22～L28+coda LoRA → final norm → 原LM head
```

L9～L21是含端点的一基编号，Python `[8:21]`；28物理层、54次逻辑block执行，Entry2次、Mixer26次、coda/norm各1次。
保留原Qwen3的GQA、Q/K norm、RoPE和全部block，不套用上游混合注意力四层对齐限制。

所有原始参数冻结：Whisper、MoE adaptor、embedding/head、28层decoder及全部原norm；原模块保持eval。
前端、Prelude与第一遍Core在no_grad中运行；M2保持计算图，第二/三遍及coda可反向。
全序列audio/模板/问题/答案统一处理。共享参数的梯度自然累加。

新增Entry rank128、每层Mixer rank128、LoRA rank16/alpha32/dropout0。
LoRA六目标为q/k/v/o/up/down，core第一遍OFF、额外两遍ON，coda七层ON一次。
保留max_passes8的七槽条件表，训练T3的两次上下文为(0,1)、(1,0)，其余槽不宣称训练过。
零门控/零LoRA B初始化，新增norm scale1；Entry/Mixer B std1e-3，A std1/sqrt(in)。
Entry只有state gate使用tanh；mix gate及Mixer gamma/delta_kappa保留原始形式，由finite检查和clip约束。

新增可训练参数：Entry851968 + Mixer7641088 + core LoRA6389760 + core条件表17472 + coda LoRA3440640
= **18340928**；原始可训练数0，优化器只收录新增Parameter一次。

## 原生Eureka输入和监督

封存S2中`input`与`answer`保持原字符串，不应用Samsone小写/ASCII清洗，不复用其预分词缓存。
user内容是音频在前、题目选项在后；使用Eureka原processor/tokenizer/chat template，**enable_thinking=False**。
teacher forcing接在与原生推理逐token相同的generation prefix之后，随后完整S2答案和一次EOS151645。
Omni模板对“完成的assistant历史消息”与“多模态user后的generation prefix”渲染不同，不能用前者取代推理前缀。
原生前缀中的空think块全部mask；音频、user、前缀、padding均label=-100，仅完整答案和EOS计算最终遍CE。

使用现有Eureka SoundFile FP32→原生mono/16k重采样→pad1280→NumPy mel128→3000帧分块，完整录音。
音频token数量由录音决定；没有Samsone的30秒裁剪、audio50或500 token限制。
显式2D attention mask，经HF4.57.6生成causal mask，同一序列位置跨三遍复用。超过原生context会带sample/path报错，不静默截断。
microbatch固定1，避免把多个样本的变长音频错误注入同一序列。loader每条创建独立NativeInputs，避免线程间audio_info串样本。
在151936维输出head前只选择受监督的前驱位置，按64个位置分块计算CE；与完整masked shifted CE数学等价。

## 提交、预检与恢复

本地审阅并同步下列清单。下面commit/push需要由用户执行：

```bash
git add --pathspec-from-file=code/RSmol/eureka_s2_l9_21x3_loopedqwen/sync_files.txt
git diff --cached --stat
git commit -m "Add frozen Eureka S2 L9-21 x3 LoopQwen training"
git push
```

远程登录节点运行；脚本自行激活Eureka、隐藏CUDA完成CPU预检，再提交一次8卡容器任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_s2_l9_21x3_loopedqwen_8gpu_5090.sh
```

只查看配方或只运行CPU预检，均不提交GPU：

```bash
bash code/RSmol/run_eureka_s2_l9_21x3_loopedqwen_8gpu_5090.sh --check-args
bash code/RSmol/run_eureka_s2_l9_21x3_loopedqwen_8gpu_5090.sh --preflight-only
```

默认从共享存储读取原始录音。可加`--audio-read-mode stage`启用原字节去重后台复制：先从共享读，全部复制后在更新边界统一切换。
stage要求tmpfs/cgroup有全部原始文件大小加64GiB余量；退出只清理带本作业owner token的独立目录。
共享读取模式不依赖tmpfs容量。CPU预检只检查全库stat与metadata，不解码全音频库；计算节点对每个保留来源运行真实输入/单遍/三遍探针。

默认输出：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_l9_21x3_loopedqwen_bf16_2epochs_gbs32_8gpu5090_v1/formal_<timestamp>/formal`。
日志位于`code/RSmol/log/eureka_s2_l9_21x3_loopedqwen/`；训练输出含metrics.jsonl、first_gradient_rank*.json、来源探针、逐轮覆盖报告及checkpoints。
metrics包含loss/LR/梯度范数、更新耗时、rank0峰值显存和定期门控/RMS诊断。

恢复时填入原outer root下最新完整checkpoint；脚本自动定位原outer root：

```bash
bash code/RSmol/run_eureka_s2_l9_21x3_loopedqwen_8gpu_5090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_l9_21x3_loopedqwen_bf16_2epochs_gbs32_8gpu5090_v1/formal_TIMESTAMP/formal/checkpoints/model--step-4263.ckpt
```

checkpoint保存完整原模型/全部新增参数及条件槽、具名AdamW moments、调度游标、每rank RNG及代码/模型/数据/环境合同。
拒绝其他训练路线、不同配方/代码/数据、较旧checkpoint覆盖已有较新checkpoint、冻结原值被改动或不完整optimizer。
恢复日志保留备份并回退到durable checkpoint。输出根由flock独占；新任务拒绝覆盖已有formal目录。
只有两轮覆盖完成、冻结状态保持、最终完整checkpoint重新加载验证通过后才输出TRAINING_PASS。

## 本地验证与边界

本地离线验证入口：`tests/validate_eureka_s2_loopedqwen.py`；使用已有隔离CPU依赖，不安装包。
测试使用真实小Qwen3-28/Whisper2/MoE、完整原tokenizer/template、真实WAV与显式小S2夹具。
包含生产维度meta库存、独立公式输出和梯度、原生单遍和初始化三遍、BF16反向/冻结、masked CE、
双CPU Gloo实际trainer及轮内/轮边界完整恢复、尾批空rank、预检不解码和提交shell链检查。
详细结果以`audit_reports/eureka_s2_loopedqwen_validation.json`为准。

本地测试不代表生产权重、CUDA/NCCL或5090已运行，也不报告真实显存/速度或收敛结果。
当前交付是训练路线；已有单遍Eureka生成/eval入口不能直接加载该循环checkpoint。
后续生成适配需要54个逻辑位置的独立KV cache，原28层cache不可共用。
