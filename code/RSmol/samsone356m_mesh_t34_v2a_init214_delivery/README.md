# V2-A同源step214两项训练：T3原地修订＋T4新增

| 版本 | 代码与训练说明 | 模块 |
|---|---|---|
| T3 | [现有T3原地修订](../samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8/README.md) | V2-A＋Loop2 LoRA；Whisper冻结 |
| T4 | [新增T4隔离版本](../samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1/README.md) | V2-A＋仅解冻Whisper block3；无LoRA |

T3包/脚本保留历史v2b名字，实际架构为V2-A，删除V/O及多头Value诊断；新route/recipe/stage明确V2-A+504 step214。
T4从修订T3复制隔离，删除LoRA执行和库存，采用原T1的block3模式/范围规则。T1/T2及既有504/505/506/507训练保持。
T3仍schema511（通过新route/recipe/code区分旧511），T4 schema512。

## 精确共同来源

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt
```

这是原schema504 Joint4 RePool，含已学LM/P1/P2/Router/QK/QueryNorm/gamma，未包含V2-A12参数；不是schema505旧V2-A step214。
各包的`source_contract_504_step214.json`完整相同，锁原source recipe/code/发布祖先SHA、step214、原四轮几何、cursor[0,214]、phase1/local214及nextLR。
实际文件SHA/size在CPU准入计算封存，计算节点重核。使用weights_only+CPU mmap，模型值复制到独立Parameter；不恢复来源Adam/moments、scheduler、RNG或cursor，不将来源Adam大tensor物化成每rank匿名常驻副本。
不需要额外读取发布文件；发布SHA只用于来源祖先合同核对。

加载先FP32覆盖原生BF16/no_init骨架，再安装目标V2-A承载。严格核完整来源keys/shape/dtype/finite/tied alias，允许的目标新增键精确只有fusion_scale/window_gate_scale/window_gate_bias三向量，各4维、全0。
显式检查完整键集合后构建目标state并strict=True加载，不使用宽泛strict=False。
已有Q/K、Norm、gamma、Router、P1/P2及全部音频值逐tensor继承；不把P2重新复制成P1，不将已学gamma重置-2。
P1/P2仍独立Parameter/storage，embedding/head仍绑定。T3在完整继承后另装新LoRA，A独立Kaiming/B0。
来源冻结摘要按原504的ALL Whisper冻结规则检查，不能因T4解冻block3改变来源冻结检查口径。
新12个零参数使初始融合回prior、窗口Gate1，在浮点容差内对齐来源504前向；新增Gate仍能学习，不能要求所有共有梯度相同。

两者新Adam0、重新seed1234/rank RNG、epoch/cursor0、E1重新开始，完整训练4264次新更新。源214仅作履历，不扣除新步数。
允许初始化214即使原目录有更晚checkpoint；此规则不改变新任务fullresume必须latest的合同。
输出根、CPU索引根和准入配置输出在任何写入前检查，禁止写入来源整个run及子目录。新版默认新route/output/index/log，来源只读。
CLI入口也在异常诊断之前执行该检查；错误配置不得通过`.failed.json`旁路写入来源目录。

## 架构、数据与LR

两版本都是32物理47逻辑、L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head，五槽六Router。
V2-A：Question/Options正文QueryRMSNorm/QK4x32、局部30有效帧Softmax、region内token概率均值、窗口分数动态融合、head概率均值读取原384维Value。
原1500位置分50x30，保留native padding；独立P2(new)-P2(native)两项可导，乘来源已学sigmoid(gamma)*窗口Gate，只注入第二遍Audio。
write1/read_final仍未注入原X2 Query；Query排除标签/格式/SEP/答案/生成后缀，不读gold；无V/O或C相关性向量/额外loss。
完整Prompt两遍条件化，不声称Prompt内单遍前缀因果性。

T3 LoRA仅L14–28七类q/k/v/o及gate/up/down投影，rank8/alpha16/scale2/drop0，第二遍全序列W+2BA，第一遍W；sharedW仍训练。
A用独立CPU Generator seed1234，B0；每次调用finally复位，不合并/临时切requires_grad。相对发布共新增3529195（Router28830+V2A1465165+LoRA2035200）。
T4无LoRA，仅解冻`audio_lm.audio_encoder.encoder.encoder.layers.3.*`的1774080个原有参数；其余音频前端/前三block/位置/输出Norm/pooler冻结eval，只有block3随train/eval变化，functional dropout/LayerDrop0。
T4同一次raw和native50保持梯度，P1主路及raw RePool侧路均回传block3；冻结输出Norm和pooler仍可传梯度，不detach或包整体no_grad。T4相对发布新增1493995，block3不是新增参数。
所有LM/P1/Router/RePool/P2均从新首步训练，SEP、绑定embedding/head永久冻结。

| 参数 | 起始LR | 峰值LR | 末次更新LR |
|---|---:|---:|---:|
| LM、FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| P1 | 1e-6 | 3e-5 | 3e-6 |
| Router | 1e-6 | 1e-4 | 1e-5 |
| V2-A Q/K、QueryNorm、gamma、动态向量 | 1e-6 | 2e-4 | 2e-5 |
| P2含LayerNorm | 1e-6 | **6e-5** | 6e-6 |
| T3 LoRA | 1e-6 | 1e-4 | 1e-5 |
| T4 Whisper block3 | 1e-7 | 5e-6 | 5e-7 |

12/13具名AdamW组，矩阵WD.01、Norm/bias/Router/Gate向量WD0（LoRA A/B矩阵WD.01），betas(.9,.999)/eps1e-8/foreachFalse/fusedFalse。
原CE/globalclip1/FP32/dropout0/noAMP-TF32-Scaler-KV-activationcheckpoint保持。
原S2 `data/Mizar/s2_samsone_paths_filtered_v2` StrongAC+AVQA只读，不用ADQA增强版、不重建manifest。
两epoch仍E1原序/E2精确495 uniform24含恒等、seed1234、shuffle seed+0/1、原tokens/labels/答案EOS保持。
N272824、8GPU micro4 GA4=GBS128，每轮2132，总4264/warmup214，单个两轮5%warmup+cosine末峰10%；E1E2不重建Adam，E2不进入phase2。

完整raw staging验证及allrank barrier后才模型/探针/训练，T3/T4各自私有/dev/shm/samsone356m_mesh_t{3|4}_<token>；owner-token、raw+32GiB余量、tmpfs/cgroup、先回收后cleanup保持，不回退共享音频。
最长真实两视图micro4GA4两临时更新分配全部Adam，CPU owning快照→校验→atomic-save/fsync→真实reload，finally恢复模型/Adam/RNG/epoch，不耗正式更新。
T4需要真实1500位置音频反向显存探针，失败不自动改批次/精度降级。
保存七个完整checkpoint：214/1000/2000/2132/3000/4000/4264，最后4264为cursor[2,0]及完整Adamstep4264。
fullresume只允许本版新route/recipe/code/source/data/index/env及全部库存/moments/RNG吻合的自身latest完整未完成断点，拒旧T3 V2-B/旧505/504源214或另一版本。

## GitHub同步

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_t34_v2a_init214_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Revise T3 to V2A LoRA and add V2A Whisper-last1 from504 step214"
git push
```

清单包括当前T3/T4、来源合同、测试/文档与已有核心依赖，不含权重/音频/训练产物。
本地仅核心代码，经用户GitHub中转到Linux；没有自动暂存/commit/push、远程访问或vc提交。
旧builder/test生成脚本为历史准备记录，不在服务器运行；同步当前完整包。

## 远程提交

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
```

T3（历史v2b文件名，实际V2-A+Loop2 LoRA）：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8_3090.sh
```

T4（V2-A+Whisper block3）：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1_3090.sh
```

各入口默认指定504 step214及原S2，首次不传resume。默认每项8张3090/64CPU/256G/原镜像/mellow_c8204d8/TF4.54.1。
--check-args只预览，--preflight-only只CPU准入，最后无参数入口只提交本版本一个两轮任务。
恢复示例（仅新版自身最新完整断点）：

```bash
CKPT="/absolute/new_T3_outer/formal/checkpoints/model--step-2132.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8_3090.sh --resume-checkpoint "$CKPT"
```

T4用自身入口和自身断点执行同样参数，不得交叉。

## 本地验证与解释边界

```powershell
python -B tests/validate_samsone356m_mesh_t34.py --experiment 3 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_mesh_t34.py --experiment 4 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_v2a_504_training_delivery.py
```

以audit_reports/samsone356m_mesh_t{3|4}_v2a_init504_validation.json latest和公共delivery报告为准。
微型已学504完整tensor/214头部是明确夹具，常规ToyWhisper/真实tokenizer-WAV-S2；独立用例覆盖真实随机WhisperTiny/BF16-no_init构造反向。
不替代生产504权重/完整真实音频/CUDA-NCCL/3090资源或准确率，远程准入/节点真实探针仍保留。
这两项共享同一504 step214起点；旧T1/T2从发布开始，旧V2-A重启版从505 step214开始，均不作为严格同初始化单因素对照。
如需分别量化LoRA或末层解冻净增益，应另有同504 step214起点、相同两轮的普通V2-A参照；本次不额外提交该任务。
旧evaluator还需显式适配这两版合同和已学Whisper范围。

最终当前源码的本地离线验收：

| 实验 | 完整CPU/Gloo用例 | 跳过 | 验收入口耗时 | 结果 |
|---|---:|---:|---:|---|
| T3 | 19/19 | 0 | 283.361秒 | PASS_LOCAL_CPU |
| T4 | 19/19 | 0 | 252.833秒 | PASS_LOCAL_CPU |

合计38项；两项源码在各自完整测试期间稳定，1720份保护来源未变。包括源504严格迁移、新12参数零初始化、原始模型继承、两项目标共有权重一致、全部具名AdamW/LR、T4双音频梯度路径、两轮实际本地staging的双rank Gloo及三个完整恢复点、真实保存重载探针，以及CLI异常路径不写来源目录。
此前定向/完整运行保留在报告历史中；以上为最终版本latest。GitHub同步、远程生产checkpoint/全库音频准入和真实3090训练由用户执行。
