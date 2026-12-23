# MMAR：CA 分支必要性与检索能力

本包仅做 MMAR1000 的 CA 侧路干预。原生正确音频50 token、第一轮 Core、第一轮后的 M1/X2，以及以未注入 X2 为 Query 的第二轮 write1/read_final 权重，在同模型同题全部条件中共用。推理在计算节点的单张 RTX3090 上运行，CPU 执行原生音频前端；不在登录节点运行 GPU 推理。

## 固定 checkpoint

| target | schema | final run | 检索/注入 |
|---|---|---|---|
| bodylast | 当前498 | formal_20261223_154945359977161 | 每候选正文最后非空白字符所在 BPE token |
| alltokens | 496 | formal_20261223_011430653749092 | 原生所有选项标签、正文及原定义内格式 token |

完整远程路径由 config.py 的原注册表绑定，最终 step4264 是唯一加载的分析权重，不重置 Q/K/V/O、Query RMSNorm 或 Router。bodylast 必须保留旧498 step214 的初始化来源 checkpoint，严格加载器只读核验它，不将其恢复为待分析模型。

bodylast 从旧214参数重新训练完整两 epoch，alltokens 从发布权重直接 S2，两者初始化历史不同。跨模型不能作为仅注入位置不同的严格单因素因果比较。

## 全部条件

每题保存9条决策：Normal、Early、CA-Off、CA-Donor、CA-Coarse、CA-Uniform、CA-Shared、CA-Label-Off、CA-Body-Off。

- Early：Read(M1, R_final(X2)) 接真实 L29–32 Coda、一次 FinalNorm 和 LM Head。不是用中间状态直接套 Head。
- CA-Off：只将新增残差置零。
- CA-Donor：只替换 CA150 特征与有效 mask；正确主路50 token 不变。沿用历史 MMAR canonical donor 方案，SHA 为 ce5920e8d0677ae3eac2dfb2307fbea5731bbe52e8cc5887ad2467158e334788，不会静默重新配对。
- CA-Coarse：每段150位置按连续3位置做有效原始帧数加权的局部均值，再重复回原位置；保持原有效 mask，不跨段。它研究 Whisper 输出池化后的分辨率，不是重新编码低分辨率音频。
- CA-Uniform：各 head 对有效位置均匀读取，保留 V/O、Query 和注入支持。
- CA-Shared：先候选内平均 O 输出，再候选之间等权平均，分配到原注入支持。避免选项长度偏置；该状态交换具有非局部性质，不能单凭 Shared 掉点证明候选专属检索不可替代。
- Label/Body-Off：仅将该类 token 上的残差置零，不删除提示文字、不修改 Query。原 query 支持内的纯格式/空白 token 不并入正文或标签消融，单独记录位置。
- bodylast 的 Label-Off=Normal、Body-Off=Off，直接复用结果并记录 alias，不重复执行，不当作独立证据。

同一题先执行一次 Prelude/Core1，再独立执行不同 CA 条件的 Core2+Coda。所有条件的 w1/r_final 相同，H^c=H_E+<w1,r_final>U2^c；记录该恒等式及 Normal-Off 效应恒等式的浮点误差，不以任意 atol/rtol 中断。

## 输入、缓存与输出

原生 SoundFile FP32→逐声道16k resample→mono→首30秒/右补齐→一次 Whisper。原主路 Pool30→50/Projector 不变；同一次 raw1500 masked Pool10→150 作为 CA。有效长度来自真实 crop mask，不按非零幅值计长，部分 bin 按实际有效帧平均。

CPU 准入核验完整 MMAR1000、原生完整 BPE 和 gold-blind Query 位置、严格最终权重与来源、canonical donor 的每份音频身份。GPU worker 重新核验封存绑定；只做字母决策诊断，不将其冒充官方自由生成分数。未知/歧义 gold 保留，监督指标不补标签。

缓存键绑定音频内容/有效长度、前处理版本、编码器实际权重、环境和源码；Projector 缓存再绑定其实际权重。缓存只写本次输出根的 _frontend_cache，不跨模型共享隐藏状态。不同模型可复用相同冻结编码器结果，但不能混用不同 Projector 的输出。

正式目录：outputs/RSmol/samsone356m_ca_branch_analysis_step4264_fp32_v1/{target}/{run}/step-4264。

每题持久化原始 logits、候选与全词表 NLL/熵、字母总概率、Brier、排名、margin、候选内容对齐、各条件检索/范数/RMSNorm/几何摘要。normal 的6个 Router token 概率以 NPZ 保存，支持本地精确计算相对数据集均值的 JS。预先固定 row0/100/200/400/700/999 保存 CA head 热图；不按结果或正确性挑案例。

不存在 memory×query 矩阵，不训练额外探针，不保存完整 hidden、prefix cache、音频或权重到回传包。

## 提交

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_ca_branch_analysis_3090.sh all --check-args
# 可选：完整 CPU 准入，无 vc/GPU 提交。
bash code/RSmol/run_samsone356m_ca_branch_analysis_3090.sh all --preflight-only
# 可选：两条3题GPU烟测，单独写 _smoke_3，不计入正式结果。
bash code/RSmol/run_samsone356m_ca_branch_analysis_3090.sh all --smoke-rows 3
# 正式两条单3090任务。
bash code/RSmol/run_samsone356m_ca_branch_analysis_3090.sh all
```

分开提交时用 bodylast 或 alltokens 替代 all；不要同时提交组入口与相同单项。默认读取旧 loop_depth/reference/audio_plan.json，其次 region_strength/reference/audio_plan.json；若旧目录已移动，显式传 --audio-plan-json /实际路径/audio_plan.json，文件必须仍是原 canonical 内容。无需旧 hidden/traces/prefix cache。

默认 pdgpu-3090、1 GPU、8 CPU、32G，环境 mellow_c8204d8，不安装依赖。身份不变时重复提交同一 target 会校验已完成题并从下一题继续；已 PASS 全部验证后直接复用。GPU UUID 只记录到运行报告，不绑定输出所有权，允许换另一张3090续跑。源码/权重/数据/环境身份改变必须使用新的 --output-root。

bodylast 的 --provenance-checkpoint 可指向内容完全相同的旧214文件的新挂载路径；该覆盖只能用于单模型目标。默认准确路径已记录于原严格评测 registry，不需要重新查找发布初始化模型。

## 检查与回传

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone356m_ca_branch_analysis/run.sh pack all --verify-only
bash code/RSmol/samsone356m_ca_branch_analysis/run.sh pack all
```

生成输出根下 samsone356m_ca_branch_analysis_all_results.tar.gz。只有全部1000题、全部条件、执行证据、数值有限、逐题与数组 checksum、原生参考覆盖完整时才能正式打包；SMOKE_PASS 不可冒充 PASS。原生 logit/argmax 差异单独保留并汇总 numerical_review_required，微小舍入不会使任务中止。回传包包括 Router 概率和预选热图，排除前端缓存和大隐藏状态。

本地功能验证使用小型真实32层 Llama 及原生产 MeshDecoder 类，不能替代本 checkpoint 在远程3090的实际验证。回传后在 C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis 做来源隔离校准、配对统计、图表与中文 HTML。
