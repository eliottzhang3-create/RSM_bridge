# MeSH 第二轮机制实验：MMAR、两份 checkpoint、单卡 3090

本包是隔离的新实验，不修改已有训练、官方评测或第一轮内部分析。Windows 本地维护核心代码，经用户 GitHub 同步，生产权重、音频与推理位于远程 Linux。统计、可视化与 HTML 在回传后的本地工作区完成。

## 固定研究对象

| target | schema | route / run（均为最终 step4264） |
|---|---|---|
| `s1s2` | 454 / MESH_STAGE2 | `samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261218_235533710792184` |
| `s2only` | 457 / MESH_STAGE2_FROM_RELEASED | `samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261220_183725605510456` |

默认 checkpoint 均在 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/<route>/<run>/formal/checkpoints/model--step-4264.ckpt`。
两者分别使用已有严格 model-only loader，不是只更换路径；恢复完整已学 Projector、LM32、FinalNorm、六 routers weight/bias。来源、schema/recipe、最终步、冻结状态、绑定 head 和参数库存由原 loader 核对，不恢复 optimizer/RNG 或读取 Stage1 训练权重。发布 checkpoint 仅用于构造和冻结参照。

两模型同时改变了训练初始化路径与 S2 学习率，跨模型差异不能单独归因为是否经过项目 Stage1。旧 Baseline 不扩跑。

## 条件与计算共享

完整 MMAR1000，原 metadata 顺序和空/重复选项保留。原始输入每题 10 条件：

- `clean/full`、`clean/early`：Early 使用第一轮写入后 memory，final read Query 为正常第二轮入口，再运行完整四层 Coda。
- `clean/drop_audio|question|options|answer|sep`：在 Coda 输入处选择 Full 或 Early 的完整隐藏向量，等价于 `H_E+(1-region_mask)*(H_F-H_E)`。使用 `torch.where` 避免重建端点引入差分舍入。保留正常 Query、路由概率和 Core 输出。
- `clean/attn_options_audio|answer_audio|answer_options`：箭头表示 Query 读取 Key/Value。只在第二轮共享 Core 的 15 层、所有头，将对应允许连接 logits 设为负无穷再 softmax。第一轮、Prelude、Coda、残差及其他连接保持。由相同第一轮分支点，各重算第二轮15层和Coda4层。

区域互斥并覆盖整个 prefix。Audio=50个投影音频位置；Options=标签和正文；Answer=answer cue **加最后 readout 空格 token**；SEP=两个特殊SEP及剩余独立文本分隔。readout在旧 `base_regions` 中是separator，但本包明确归入Answer。不存在输入GT字母。mixed BPE归属拒绝，不默默混入某组。

额外条件：

- `silence/full|early`：正确音频与静音对照。原生 SoundFile FP32→逐声道16k→mono→首30秒/右补480000。静音在处理后波形置零，保留原有效长度和padding mask，经真实 Whisper 与本模型 Projector。不是清零audio embedding。保留两个SEP、50个音频位置和正常LM mask。相同特征mask的静音前端可以复用。
- `rotation_01/...` 等：K个选项的全部K次循环置换，原顺序复用clean。每次重新构造原生prompt/BPE；每个选项均出现在每个位置一次。只做Full/Early，不扩展区域×音频×置换的组合。
- 正确项排名、置信度、熵、NLL、Brier、翻转与温度分析全部复用保存logits，不另做推理。

原 MMAR 共3653个原始/置换视图，其中2653个新增置换。每模型17,306条决策，两模型34,612条。Accuracy严格1000题；GT仅唯一strip/lower精确映射，无法映射保留为不可用，概率损失不补标签。记录全部原候选字母logits、完整词表归一化量、字母总质量、Top10、rank/margin、原始选项身份对齐概率。这里是首答案字母诊断，非官方自由生成分数。

## 精度、设备与校验

单3090、LM batch1、FP32、eval/inference_mode、noAMP/noTF32/noKV、无训练、无截断。实际层为13＋15×2＋4，FinalNorm/head各一次。完整序列Coda重算，不能只处理readout。

为保持旧CPU前端缓存和静音对照的一致性，所有新音频前端固定CPU/单Torch线程；LM及全部干预在3090。Whisper与Projector仅按需执行，音频模块和LM设备分离在审计中明确记录，不自动改变精度或样本量。

首三题、末题和恢复首个新题记录native完整词表对照、显式因果mask空操作对照、Early/Full端点和增量恒等式诊断。浮点差异仅记录，不使用任意严格容差中止；形状、finite、真实层/router/Norm轨迹、身份和覆盖错误仍停止。`PASS`代表完整执行，`numerical_review_required`提示argmax差异需要本地复核。

## 旧结果和缓存复用

`s1s2` 默认只读查找：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_mmar_analysis_step4264_fp32_v1/mesh_v2
```

核对旧PASS1000、旧collector源码身份/协议、checkpoint/catalog/prompt/assets、逐行checksum、音频encoded SHA以及缓存字节/shape/dtype/tensor SHA。只复用匹配CPU前端的完整prefix。保存旧CPU与当前GPU Full/Early的差异，不覆盖旧记录。原始traces没有完整序列向量，不能直接产生新干预，也不要求读取/传回它们。

若默认prior目录不存在或某题prefix payload缺失，该题使用同一CPU前端重新编码；**存在但损坏、身份不匹配则报错**。`--prior-root /实际/mesh结果目录` 可指定旧目录，`--no-prefix-reuse` 可明确禁用。`s2only` 不使用旧模型的已投影音频。原有λ、15读槽屏蔽和静态化实验不重跑。

## 同步与提交

本地仓库根按清单审阅后自行Git同步（本任务不自动commit/push）：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_second_loop/sync_files.txt
git diff --cached --stat
git commit -m "Add paired MeSH second-loop mechanism experiments on MMAR"
git push
```

远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_second_loop_3090.sh all --check-args
bash code/RSmol/run_samsone356m_mesh_second_loop_3090.sh all
```

`all`：先两个独立CPU子进程依次严格加载、校验全部原/置换prompt并退出，全部CPU模型释放后只提交**一个单3090计算节点作业**，节点内s1s2→s2only依次执行。一份失败后释放再继续另一份，最终整体非零并保留分模型状态。CPU准入失败的模型不提交；其他已通过模型可运行。日志/密封准入在 `code/RSmol/log/samsone356m_mesh_second_loop/`。仍用原镜像、mellow_c8204d8、Transformers4.54.1和pdgpu-3090/1GPU8CPU32G/1node。保留容器CUDA隔离，不把宿主UUID当CUDA ordinal。

也可分别提交（是替代用法，不与all重复提交）：

```bash
bash code/RSmol/run_samsone356m_mesh_second_loop_3090.sh s1s2
bash code/RSmol/run_samsone356m_mesh_second_loop_3090.sh s2only
```

`--check-args`仅标准库预览，无资产读取/模型导入/提交。`--preflight-only`只执行完整CPU准入，无vc。checkpoint覆盖限单模型。output-root可共同覆盖，不能与代码、数据、权重和旧结果目录重叠。提交后不要修改运行checkout或git pull。

## 输出、中断恢复与回传

默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_second_loop_mmar_step4264_fp32_v1/
  s1s2/formal_20261218_235533710792184/step-4264/
  s2only/formal_20261220_183725605510456/step-4264/
```

每题全部条件完成才fsync写入questions和progress；中断只重算未完成题，已完成行校验后复用。断尾先备份，完整坏行拒绝。输出锁和包含执行环境的身份防混写；恢复使用相同入口参数和软件环境。已完成重提不再推理。无需新增大规模prefix_cache或traces，只逐题在内存共享分支点。

两模型均PASS1000后，在登录节点只做CPU结果核验和打包：

```bash
bash code/RSmol/samsone356m_mesh_second_loop/run.sh pack all
```

生成默认输出根下 `samsone356m_mesh_second_loop_all_results.tar.gz`。只回传此包到：

```text
C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis
```

包含完整逐题决策、所有置换prompt/token IDs、区域路由均值和增量尺度、静音/正确音频指纹、数值诊断、身份和SHA manifest；不含权重、音频、完整注意力矩阵、prefix cache或traces。分模型失败可先 `pack s1s2` 或 `pack s2only`；`pack all --verify-only`只核验不压缩。打包核两模型相同题面/BPE/正确及静音waveform/features，不比较各自已学Projector输出。

## 本地验证范围

使用已有 `.hrm_test_runtime`，不安装依赖。测试覆盖两schema各自严格恢复、两种attention后端真实小32层模型、Full/Early独立参考、区域输入精确选择、15层全部头的真实敲除概率、第一轮/Coda不敲除、异常清理、MMAR1000全部3653原生BPE置换和GT不入模型、实际多声道/多采样率WAV与静音mask、缓存身份/缺失/损坏/跨模型拒绝、逐题中断恢复和完成复用、单卡提交资源与CPU释放顺序、紧凑打包。

本地CPU测试不代表远程生产checkpoint、完整音频、CUDA显存/吞吐或实际准确率已经验证；正式结果以计算节点输出为准。最新报告见 `audit_reports/samsone356m_mesh_second_loop_validation.json`。
