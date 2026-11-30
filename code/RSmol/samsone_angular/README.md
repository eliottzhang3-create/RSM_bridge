# Samsone：最后输入位置的层间角距离与双向 Kneedle（8×5090）

本实验独立于已有 CKA、单层/三层消融、tracing、S2 训练及评测。使用原始完整
`samsone_134m_model_bf16.ckpt`（30 个原始物理 block），不是最近训练的循环模型。
参考 [ETD §2.1、附录 A/C](https://arxiv.org/pdf/2510.07358)。只做观测，不删层、不循环、不训练、不生成答案正文。

## 输入与数值口径

* ReasonAQA：**原固定 5000 题全部使用**，不是 tracing 筛出的 500 题。
* MMAU test-mini：**完整 1000 题**；按此前用户指定三类保留 perception331 / semantic230 / reasoning439。
* 两数据集分别统计。ReasonAQA 按 audiocaps_mcq / clotho_mcq / clotho_aqa_yesno 分组。
* 继续使用已验证的原生 prefix：学习 SEP、50 audio tokens、学习 SEP、动态有效文本。
* 原题面和选项经原生规范化，精确追加 ` answer: `；没有题末 EOT、固定256、PAD17。
* SoundFile 解码、16k、先重采样各声道后 mono、**开头30秒**或右补零480000。
* 完整参数/前向 BF16，无 autocast；eval、seed1234、TF32off、无 KV cache、无自由生成。
* 主实验无正确性筛选、无静音筛选。额外保存原有裸小写字母／yes-no 完整34111词表
  likelihood 决策，辅助画答对/答错条件曲线，不改变主样本集合。

新 manifest 从**此前原生完整 manifest**逐记录原样复制，重新验证完整词表、prompt IDs、
候选 token 和实际音频摘要；保留原题号和记录身份，不读取 `selection.json`。
旧输入和结果只读，不把旧清单中的 Mizar token IDs 直接拿来用。

默认 source：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/samsone_tracing_reasonaqa_native_bf16_8gpu3090_v1/manifest.json
/hpc_stor03/sjtu_home/jinwei.zhang/data/samsone_tracing_mmau_native_bf16_8gpu3090_v1/manifest.json
```

这是旧 tracing 的**完整输入池**目录。若已移动，使用 `--source-manifest /实际路径/manifest.json`；
不能传500题清单、`selection.json`、原始metadata或 Mizar 格式清单。

## 采集位置与角距离

每题只保留最后一个有效输入位置（不是生成的答案 token），共31个状态：

* h[0] = L1实际输入；
* h[b] = Lb原始输出 = L(b+1)输入（b=1..29）；
* h[30] = L30原始输出、**最终RMSNorm之前**。

通过30个 block 的输入 hook 与末层输出 hook 采集；另观察 final norm 实际输入，逐值核对 h30。
不使用 HF `hidden_states[-1]` 代替 raw h30。每rank第一题核对 capture前后完整logits、cache
prefill/no-cache、重复采集、h0/embedding、h30/pre-norm 相同；其他题单次 clean LM 前向。
这些少量对照前向额外计算，不计作新增题目。

```text
d_i(a,b) = arccos(clip(dot(h_i[a],h_i[b])/(norm(h_i[a])*norm(h_i[b])), -1, 1)) / pi
D(a,b) = mean_i d_i(a,b)
A_j = D(j-1,j), j=1..30
```

BF16原始值先精确转FP32保存，角距离在CPU FP64计算。clip仅防余弦浮点越界，不裁剪统计；
零范数或非有限状态报错，不通过加epsilon制造距离。逐题先算角度再等权平均，绝不先平均
向量再求角度；不做CKA中心化、PCA或token均值池化。

同一次前向计算完整31×31矩阵，输出n=1..15曲线，覆盖短跨度3/4/5和长跨度6..15；
n是跨层跨度，不是循环次数。另存L2 norm和 `||h[j]-h[j-1]|| / ||h[j-1]||` 作为幅度辅助。
6000题全部原始末位置向量精确转FP32后约409MiB；不保存全序列隐藏状态。

## 双向拐点：坐标和失败情况都显式保存

固定使用公开 `kneed v0.8.5`，`S=1, curve=convex, direction=decreasing,
interp_method=polynomial, polynomial_degree=2, online=True`。

源码及BSD-3-Clause许可证随包交付。`vendor/provenance.json`记录官方URL、原始/适配SHA。
仅将SciPy的两个导入替换为受限NumPy兼容层：一维order1/clip极值，以及原节点线性插值；
上游的拟合、归一化、曲线变换、阈值和online选择源码保持原样。不需要安装kneed或SciPy，
也不改用户环境。`all_knees`、差分曲线、拟合曲线、阈值、R²、形状警示全部保留。

固定流程（这是本实验明确的坐标约定，不声称论文公开了所有实现细节）：

1. 对30点 `(j,A_j)` 从前向后检测。候选 e 的解释为独立前段 L1..e。
2. 从末端回看 `A30,A29,...,A(e+1)`，用新的递增坐标 t=1..30-e 检测末段长度 d。
3. 映射为 encoder=L1..e，core=L(e+1)..L(30-d)，decoder=L(31-d)..L30。
4. None、只返回端点、边界重叠、core为空或点数不足都明确标记；不强行取一个最优核心。
5. 有内部候选但拟合并非全程凸递减时，保留候选与 `shape_caution`；不把曲线拟合成功
   说成真实存在阶段边界，更不说成音频融合结束或循环最佳范围。

预先固定敏感性检查：S=.5/1/2；无多项式平滑；排除L1；正向仅L1..15/20/25。
主结果永远使用上述30点/二次/S1口径，不按结果好看与否挑参数。

默认2000次按**整题曲线**bootstrap（seed1234；各固定顺序分组seed加组序号）：
所有n=1..15平均曲线给点态95%CI；每次重做正向/反向边界。频率保留None/失败，
分段分位数仅在有效联合检测条件下计算，并同时输出成功率。`valid_joint_fraction`仅表示内部
候选没有重叠、几何上能形成三段，不等于机制验证；另存 `shape_supported_joint_fraction`
与形状警示计数。它们不是同时置信带。
主总体、原分组、答对/答错次要分组分别计算，不把不同组混成6000题一条主曲线。

## 同步与提交

本地Windows改代码，经GitHub同步到远程Linux。`sync_files.txt`列完整依赖；运行时不联网、
不装包、不下载模型。以下在远程仓库根 `/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM` 执行。

```bash
# 两个独立作业；各自 pdgpu-5090 / 8GPU / 64CPU / 256G / 1node
bash code/RSmol/run_samsone_angular_reasonaqa5000_8gpu_5090.sh
bash code/RSmol/run_samsone_angular_mmau1000_8gpu_5090.sh
```

先预览，不读生产资产、不提交：

```bash
bash code/RSmol/run_samsone_angular_reasonaqa5000_8gpu_5090.sh --check-args
bash code/RSmol/run_samsone_angular_mmau1000_8gpu_5090.sh --check-args
```

只完成登录节点环境/完整输入预检，不提交：

```bash
bash code/RSmol/run_samsone_angular_reasonaqa5000_8gpu_5090.sh --preflight-only
bash code/RSmol/run_samsone_angular_mmau1000_8gpu_5090.sh --preflight-only
```

常规提交会自动完成这些CPU检查；完整checkpoint严格构造与BF16/5090验证在分配的GPU节点执行。
每项8进程分题；不为每个n或每层重新启动作业。镜像、conda路径沿用已成功环境
`mellow_c8204d8`。支持 `SAMSONE_CONDA_ENV` / `RSMOL_CONDA_BASE` 覆盖现有环境。
`--checkpoint`仅用于显式指定原始完整模型；不支持S2循环checkpoint。不要把训练权重混入本实验。

## 输出与日志

两个根目录：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone_angular_reasonaqa5000_native_bf16_8gpu5090_v1/
  samsone_angular_mmau1000_native_bf16_8gpu5090_v1/
```

新manifest放在同名 `/hpc_stor03/sjtu_home/jinwei.zhang/data/<实验名>/manifest.json`，与旧source分离。
自定义使用 `--manifest` / `--output-dir`；输入必须在输出之外。

* 队列/环境/合并/CPU统计日志：远程仓库 `code/RSmol/log/samsone_angular/` 下
  `samsone-angular-<task>-<id>.JOB.log`。提交报告打印实际路径，记录 `vc_args`。
* 模型逐题进度：输出根 `torchrun.log`，每题 `ANGULAR_SAMPLE_DONE`，八rank各自计数。
* 每rank：`ranks/rankXX/{samples.jsonl,controls.json,model_report.json,progress.json,done.json}`；
  失败看同目录 `error.json`，及根 `failure_*.json` / `analysis_report.json` 的 `failed_phase`。
* 根：`run_config.json`、`raw_complete.json`、`decisions.jsonl`、`row_map.json`、
  `last_token_states.npz`，及 `boundaries/00000.pt` 和对应身份/摘要JSON。
* 默认统计子目录 `analysis_b2000_seed1234/`：
  `analysis_report.json`、`curves.csv`、`mean_distance_matrix.csv`、`norms.csv`、
  `angular_distances.npz`、`boundaries.json`、`bootstrap_boundaries.csv`、`plots/`。
* 图8类各PNG+SVG：`adjacent_all`、`adjacent_groups`、`span_curves`、
  `boundary_distance_matrix`、`kneedle_diagnostics`、`bootstrap_boundaries`、
  `norm_and_relative_update`、`correct_incorrect_secondary`。

```bash
# ReasonAQA逐题进度（MMAU换实验名）
tail -f /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone_angular_reasonaqa5000_native_bf16_8gpu5090_v1/torchrun.log

# 最终状态
cat /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone_angular_reasonaqa5000_native_bf16_8gpu5090_v1/analysis_report.json
```

`SUBMITTED`只表示入队。最终以根及统计子目录报告、原题数与完整覆盖为准。
`PASS_NUMERIC_PLOTS_UNAVAILABLE`表示数值完成但缺绘图库；保留数值并明确告知，不登记图片成功。
边界检测失败可以与数值计算成功并存：没有可靠拐点本身就是结果，不伪造阶段划分。

## 中断续跑、CPU重算和重绘

重复原提交命令补剩余题；逐题先持久化状态再写sealed journal。中途写了一半的末行先备份，
完整坏行、重复/错分片、错误身份、坏缓存和进度超过持久行数拒绝。不要并发提交同一输出目录。
GPU提取全部完成后 `raw_complete.json` 标记，后续相同任务可跳过模型提取，仅重做CPU统计。

```bash
# 仅CPU重做统计：无需原模型/音频；不启动torchrun、不使用GPU
bash code/RSmol/samsone_angular/run.sh analyze --task reasonaqa
bash code/RSmol/samsone_angular/run.sh analyze --task mmau

# 更改bootstrap次数自动使用新统计子目录，保留原2000次结果
bash code/RSmol/samsone_angular/run.sh analyze --task mmau --bootstrap-repeats 4000

# 仅重绘PNG/SVG
bash code/RSmol/samsone_angular/run.sh plot --task reasonaqa
bash code/RSmol/samsone_angular/run.sh plot --task mmau
```

CPU分析只依赖合并后的根 `run_config.json/raw_complete.json/last_token_states.npz/decisions.jsonl/row_map.json`
与当前分析代码/NumPy；不读checkpoint和音频。修改分析算法后可显式使用新 `--analysis-dir`
（必须在本输出内部）保留旧统计；同目录算法或源数据身份冲突拒绝。

## 验证边界

本地最终 **15/15 CPU验收通过，无skip**，见 `audit_reports/samsone_angular_validation.json`。
覆盖真实CPU BF16小30层Llama eager/SDPA原生prefix与31状态/最终norm对照、完整官方tokenizer、
合成1000/5000清单、数学定义、固定Kneedle来源/兼容层/反向层号、bootstrap失败比例、真实Bash两个入口、
八个全新CPU进程的生产worker/Gloo及不重新前向续跑、13题中断后只补7题、失败报告及错输出不覆盖。
另用明确合成的24题执行默认2000次bootstrap和八类真实PNG/SVG，已检查联系图，无裁切/缺图；
见 `audit_reports/samsone_angular_plot_validation.json`，不将这些合成曲线当作Samsone实测结果。
固定上游算法文件只有SciPy导入替换；源码SHA逆向重建检查通过。3个Bash入口、README5块Bash、
20份Python3.10语法及132项同步清单存在/未忽略检查完成；49份母本文件摘要保持。

首轮13项中的一项测试夹具错误地把静态规范化函数绑定为实例方法，已修复测试并保留失败历史；
生产数值路径不涉及此夹具错误。生产checkpoint、真实音频和5090 CUDA仍需远程执行；
本地夹具通过不等于生产实验完成。未自动commit/push或提交GPU，实际结果以同步提交后输出为准。
