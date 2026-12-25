# T2：发布Samsone356M初始化，两epoch隔离训练

原MeSH＋第二遍Core专用LoRA。共享基础LM/P1/Router同时训练；Whisper全冻结，无RePool。

本包samsone356m_mesh_l14_28x2_t2_loop2_lora_r8，schema510，独立stage/route/输出/日志/CPU索引/tmpfs，不修改既有495/V2-A/B/C或其他训练。
主要结构来自495两轮MeSH；运维采用503修复后的完整staging/独立CPU快照/真实保存重载流程。

## 统一初始化和数据

默认严格载入`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。
发布SHA锁为`8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
先完整FP32加载原生模型，再安装fresh MeSH Router；不加载214、已训练MeSH或Speech Stage1权重，不恢复来源Adam/RNG/调度/数据位置。
32物理47逻辑：L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head，五槽六Router。
原P1/全部32层LM/FinalNorm及Router均从第一步训练；SEP、绑定embedding/head永久冻结。

原S2只读`data/Mizar/s2_samsone_paths_filtered_v2`（StrongAC＋AVQA），不用ADQA升级版，不重建manifest。
E1原序，E2精确495 uniform24含恒等；seed1234、shuffle seed+0/+1、原答案正文/EOS保持。
独立CPU索引只记录两视图，不执行历史E3/E4。Query正文归属仅T3使用，不改变原tokens、labels或答案。

## 本实验范围

LoRA仅L14–28的q/k/v/o_proj及MLP gate/up/down_proj七投影，rank8/alpha16/scale2/dropout0，共2035200新增参数。
第一遍用W，第二遍用W+2BA，作用第二遍完整序列；基础W仍训练。A在独立CPU RNG seed1234作用域Kaiming初始化，B全0。
T2/T3相同A初值，共有发布tensor和训练RNG不受安装影响，保留原weight/bias对象和state名称。
每次block调用显式选择，finally复位；不合并权重、不动态切requires_grad、不在Prelude/Coda或Router/RePool模块加LoRA。
B0时首步A任务梯度可为0但仍进入Adam，不强制所有新参数首步非零；B学习后A可获得任务梯度。

## 两epoch调度和资源

| 参数 | 起始LR | 峰值LR | 末次更新LR |
|---|---:|---:|---:|
| 所有LM/FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| P1 | 1e-6 | 3e-5 | 3e-6 |
| Router | 1e-6 | 1e-4 | 1e-5 |
| Loop2 LoRA | 1e-6 | 1e-4 | 1e-5 |

单个两epoch周期，5%linearwarmup＋cosine到各峰值10%。E1→E2不重建优化器；E2完成后结束，不进入第二个周期。
共有参数LR与495逐点一致；T3 RePool LR与原506首周期逐点一致。新增Whisper/LoRA LR为本次实验配置。
8个固定具名AdamW组、参数无遗漏/重复；矩阵WD0.01，Norm/bias/Router/Gate向量WD0，LoRA A/B矩阵WD0.01。
betas(.9,.999)/eps1e-8/foreachFalse/fusedFalse，原答案+EOS CE、全局clip1。
全FP32/dropout0/noAMP-TF32-Scaler-KV-activationcheckpoint；不自动改单路线精度、批次或裁剪方式。
默认8GPU×micro4×GA4=GBS128/64CPU256G/pdgpu-3090。N272824每epoch2132，总4264，warmup214；不补齐/丢尾/跨轮拼尾。

节点完成全部raw staging/stat-size及all-rank barrier后才构造模型、探针、训练。
私有`/dev/shm/samsone356m_mesh_t2_<token>`，raw＋32GiB余量、owner-token/tmpfs-cgroup/回收后cleanup保持，不回退共享音频。
开训前最长实际两视图micro4GA4两临时更新，分配全部Adam并真实CPU owning snapshot→atomic-save/fsync→reload，finally恢复model/optimizer/RNG/epoch，不消耗正式更新。
T1需实测1500位置音频反向峰值，不只按参数量估计；探针失败不改变本实验配方继续。

统一保留七个完整断点：214/1000/2000/2132/3000/4000/4264。
完整模型、全部Adam/moments、调度、epoch/cursor、rank RNG、data/index/code/env/发布来源身份均保存。
最终4264为cursor[2,0]、完成4264步Adam状态，绝不切phase2或清空Adam。fullresume只接受本路线最新完整未完成断点，拒其它T实验或旧任务。

## 同步与提交

本地核心代码经GitHub到远程Linux；权重、完整数据、GPU仍仅远程。不自动暂存/commit/push或远程提交。
先审阅公共交付目录`samsone356m_mesh_t123_delivery`同步清单，再在远程RSLAM根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t2_loop2_lora_r8_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t2_loop2_lora_r8_3090.sh
```

无参数先CPU准入后仅提交本T2一个两轮任务。默认发布checkpoint及原S2已设，首次不传resume。
只做CPU准入：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t2_loop2_lora_r8_3090.sh --preflight-only
```

恢复本任务自身最新完整断点：

```bash
CKPT="/absolute/t2_outer/formal/checkpoints/model--step-2132.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t2_loop2_lora_r8_3090.sh --resume-checkpoint "$CKPT"
```

本地证据见`audit_reports/samsone356m_mesh_t2_validation.json`的latest和公共delivery报告。
微型LM/明确ToyWhisper与BF16发布夹具/真实tokenizer-WAV-S2，另有实际随机WhisperTiny结构构造和反向测试。
本地结果不替代生产权重/全库音频、CUDA/NCCL、3090显存吞吐或收敛；远程CPU准入和实际GPU探针核真实链路。
