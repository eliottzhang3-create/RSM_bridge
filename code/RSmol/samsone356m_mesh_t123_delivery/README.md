> 当前T3已按用户要求原地改为V2-A＋Loop2 LoRA，来源改为原504 step214；其历史脚本名仍含v2b。另有同来源V2-A＋Whisper block3的T4。当前实现、同步和提交请看[新版交付说明](../samsone356m_mesh_t34_v2a_init214_delivery/README.md)。下文旧T3 V2-B配置与42项验收记录保留作历史；T1/T2原实验保持不变。

# MeSH T1/T2/T3两epoch隔离实验交付

三个独立训练包分别复制已有495 MeSH结构/506 V2-B结构；采用503修复后的完整staging和CPU独立快照保存运维流程。
原495、V2-A init214、V2-B/V2-C、Speech及历史训练评测代码均不修改。

| 实验 | 训练说明 | schema |
|---|---|---:|
| T1 | [samsone356m_mesh_l14_28x2_t1_whisper_last1](../samsone356m_mesh_l14_28x2_t1_whisper_last1/README.md) | 509 |
| T2 | [samsone356m_mesh_l14_28x2_t2_loop2_lora_r8](../samsone356m_mesh_l14_28x2_t2_loop2_lora_r8/README.md) | 510 |
| T3 | [samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8](../samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8/README.md) | 511 |

## 三项实验边界

- T1：MeSH L14–28两遍＋只解冻Whisper block3，含内部Norm；输出Norm冻结但传梯度。无RePool、无LoRA。
- T2：MeSH L14–28两遍＋Loop2 LoRA r8/alpha16/scale2/drop0，七投影。Whisper冻结，无RePool。
- T3：完整V2-B＋与T2相同的Loop2 LoRA。Whisper冻结；原Q/K4x32、Value4x96、独立V/O、动态融合/window Gate及独立P2保持。

三者都从同一个发布Samsone356M完整checkpoint初始化，P1/全部32层LM/FinalNorm/六Router从首步训练。
不从V2-A step214或已训练MeSH开始，不使用历史E3/E4视图或额外Speech数据。
T2/T3只有第二遍Core使用W+2BA；第一遍、Prelude、Coda和Router不加LoRA，基础W并行训练，不是LoRA-only。
A用独立CPU Generator seed1234，T2/T3逐tensor相同，B0；共有参数/RNG保持。
T2初始函数对齐普通MeSH，T3初始函数对齐原V2-B；不要求完整V2-B初始函数等于普通MeSH。
T1解冻的是1774080个既有参数；T2新增2035200个LoRA，T3相对发布总新增3824107。

## 共同训练配方

发布来源`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，严格核既定SHA。
原S2 `data/Mizar/s2_samsone_paths_filtered_v2`（StrongAC＋AVQA）只读，不用ADQA增强manifest。
E1原序/E2精确495 uniform24含恒等，seed1234、shuffle seed+0/+1、原tokens/labels/答案正文EOS保持。
每项8GPU×micro4×GA4=GBS128；N272824每轮2132、总4264、warmup214，一个两轮cosine周期。
E1→E2不重置Adam；E2结束保留4264步完整Adam，不触发Joint4 phase2。

| 参数 | 起始LR | 峰值LR | 末次更新LR |
|---|---:|---:|---:|
| LM/FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| P1 | 1e-6 | 3e-5 | 3e-6 |
| Router | 1e-6 | 1e-4 | 1e-5 |
| T1 Whisper block3 | 1e-7 | 5e-6 | 5e-7 |
| T2/T3 LoRA | 1e-6 | 1e-4 | 1e-5 |
| T3 Q/K、Norm、Gate、动态向量、V/O | 1e-6 | 2e-4 | 2e-5 |
| T3 P2含LayerNorm | 1e-6 | 6e-5 | 6e-6 |

共享参数逐点LR同495；T3 RePool/P2逐点LR同506首周期，保留原浮点计算顺序。
9/8/12个具名AdamW组覆盖参数一次；矩阵WD0.01、Norm/bias/Router/Gate向量WD0，LoRA A/B矩阵WD0.01。
共同AdamW(.9,.999)/eps1e-8/foreachFalse/fusedFalse、原CE/全局clip1、FP32/dropout0/noAMP-TF32-Scaler-KV-activationcheckpoint。
Whisper局部梯度或LoRA加入后，全局clip范数自然可变，不要求共有参数训练轨迹相同。

节点全部raw staging完成、校验及全rank同步后才构造模型/探针/训练。
私有`/dev/shm/samsone356m_mesh_t1_...`、`t2_...`、`t3_...`，各自owner-token/tmpfs-cgroup/32GiB余量及回收cleanup，不回退共享音频。
每项独立CPU准入，节点最长真实视图micro4GA4两临时更新分配全Adam，实际保存重载后完整恢复状态，再正式训练。
T1会新增1500位置音频反向激活；探针失败即停止，不单独改批次/精度或降级继续。
统一保留214/1000/2000/2132/3000/4000/4264七个完整断点。

## 本地同步GitHub

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_t123_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated released-init MeSH T1 T2 T3 two-epoch ablations"
git push
```

清单包括三包/配置tokenizer资产/测试/文档/已有核心依赖，不含生产权重、音频或训练产物。
builder仅记录一次性复制过程，远程同步当前完整包，不运行builder。
本地仅核心代码；生产权重、数据和GPU在远程Linux。未自动Git暂存/commit/push、远程访问或真实vc提交。

## 远程逐项提交

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
```

T1：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t1_whisper_last1_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t1_whisper_last1_3090.sh
```

T2：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t2_loop2_lora_r8_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t2_loop2_lora_r8_3090.sh
```

T3：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8_3090.sh
```

默认每条命令只提交自身一个8GPU/64CPU/256G/pdgpu-3090任务，原镜像/mellow_c8204d8/Transformers4.54.1。
无参数默认发布权重/原S2，不需要给--checkpoint，首次不传resume。
只做CPU准入，将--check-args换成--preflight-only；恢复只传各自路线最新完整--resume-checkpoint，不能跨T实验。

## 验证与对比

```powershell
python -B tests/validate_samsone356m_mesh_t123.py --experiment 1 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_mesh_t123.py --experiment 2 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_mesh_t123.py --experiment 3 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_mesh_t123_delivery.py
```

以三个`audit_reports/samsone356m_mesh_t{1,2,3}_validation.json`的latest和公共delivery报告为准。
本地使用微型native32、完整tokenizer/真实WAV/封存S2及明确ToyWhisper/发布BF16夹具；指定测试使用实际随机WhisperTiny、真实BF16/no_init构造和反向。
不把夹具当生产权重或收敛结果；真实来源、全库音频/CUDA/NCCL/3090资源和准确率未运行，正式节点探针仍保留。

T1/T2对照原495发布初始化两epoch；T3同时对照T2及506发布初始化的E2模型step4264，不用四轮8528或V2-A init214当同起点参照。
四格MeSH/LoRA/V2-B/V2-B+LoRA可判断协同；统计多seed属于后续实验设计，不额外自动提交。
旧评测入口未注册本次509/510/511，后续需显式适配各自架构和Whisper解冻权重。

最终完整本地CPU/Gloo验收：T1、T2、T3各14/14，合计42项、零跳过；最终分别241.146/258.415/305.073秒。
三项源码在各自完整测试期间稳定，1665份受保护既有来源未变；历史失败与定向运行保留于各validation报告。

最终T1入口预览已明确区分shared_initial1e-6与audio_initial1e-7。修正仅涉及预览文字，真实训练率始终未变；随后当前确切源码重新完整14/14通过，241.146秒。
