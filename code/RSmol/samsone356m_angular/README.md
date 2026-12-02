# Samsone356M：ReasonAQA5000 层间角距离与双向 Kneedle（4×3090）

独立复制自原 `samsone_angular`；模型构造、完整360M配置/分词资产和四卡绑定复制自
已跑通的 `samsone356m_tracing`。原134M angular、356M tracing、训练和评测代码保持。
本地Windows修改核心代码，通过GitHub中转，生产权重、音频和结果留在远程Linux。

## 实验合同

- 原发布完整 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。
  strict恢复全部音频编码器、projector、SEP、32个物理文本block；无训练、循环、删层或生成。
- 原SmolLM2-360M：hidden960、MLP2560、15:5 GQA、RoPE100000、RMS epsilon1e-5、
  embedding/head绑定、34111裁剪词表。完整配置和tokenizer随代码交付；不需要基础360M权重。
- 完整参数及前向BF16、eval/inference_mode、batch1、seed1234、无AMP、TF32off、正式采集无KV cache。
- **固定ReasonAQA原5000题全部使用**，保持原题号/顺序、audiocaps_mcq/clotho_mcq/clotho_aqa_yesno分组；
  不读取selection.json，不筛选答对/静音题，不采用tracing入选500。
- SoundFile FP32解码，各声道重采样16k后mono，首30秒或右补480000；Whisper50个audio token。
  `[SEP][audio50][SEP][dynamic text]`，原生规范化后精确追加 ` answer: `，无题末EOT/固定256/PAD17。
- 保存完整34111词表FP32 logsoftmax/FP64 exp得到的裸小写字母或yes/no决策，仅用于答对/错次要分组。

## 完整输入池和准备

默认只读复用：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/samsone356m_tracing_reasonaqa_native_bf16_32layers_4gpu3090_v1/manifest.json
```

若默认清单缺失，先用CPU从同一固定源
`/hpc_stor03/sjtu_home/jinwei.zhang/data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json`
准备完整native5000清单，随后复制为独立angular清单；不启动GPU tracing。
生成共享native清单时使用原tracing随代码交付的360M资产路径，保持其tokenizer_path身份，方便后续tracing复用。
已有清单不会重写。自定义 `--source-manifest` 必须存在且为完整356M四卡native清单；不隐式替换自定义路径。
逐题重新核对完整tokenizer后端/BPE、规范化文本、prompt/candidate IDs、音频内容摘要及完整顺序。
原Mizar清单仅由CPU转换器读取，不直接当作angular source。

## 采集、数学与边界坐标

每题采集最后一个有效输入位置，`h0…h32` 共33个960维向量。
`h0`是L1实际输入；`hb`是Lb原始输出/下一层输入；`h32`在最终RMSNorm之前。
32个输入hooks和末层输出hook只读采集，另与final norm实际输入逐值核验。
每rank首题额外核对观察前后完整logits、cache/no-cache prefill、重复采集和首尾位置；正式每题一次clean前向。

```text
d_i(a,b) = acos(clip(dot(h_i[a],h_i[b])/(norm(h_i[a])*norm(h_i[b])), -1, 1)) / pi
D(a,b) = mean_i d_i(a,b)
A_j = D(j-1,j), j=1…32
```

先逐题求角再等题权平均；零范数和非有限值拒绝，不加epsilon。
逐题缓存保存原始BF16，合并后精确转FP32存NPZ，距离/范数在CPU FP64计算。
5000×33×960个FP32值未压缩约604MiB，另有逐题BF16缓存约302MiB及文件头/审计记录。
同一次采集计算33×33完整距离矩阵、span1…16曲线（1…15可与原实验对应）、L2范数及相邻相对更新幅度。

沿用vendored kneed0.8.5（BSD3和来源SHA随包）：S1、convex/decreasing、二次多项式、online。
前向A1…A32得到encoder末层e；反向A32…A(e+1)，新坐标t=1…32-e得到decoder长度d。
映射encoder=L1…e，core=L(e+1)…L(32-d)，decoder=L(33-d)…L32。
保留None、端点、点数不足、空core/重叠及shape_caution，不强迫分段，也不将候选解释为最佳循环范围或音频融合结束。
保留S=.5/1/2、无多项式、排除L1、前向L1…15/20/25敏感性。
默认整题bootstrap2000次/seed1234，各span点态95%CI，每次重新双向检测，保留失败频率、
valid_joint_fraction、shape_supported_joint_fraction及仅在有效联合检测条件下的分位数。

## GitHub同步和远程提交

本地PowerShell，在仓库根执行，审阅后自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_angular/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M angular ReasonAQA5000 on 4x3090"
git push
```

远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_angular_reasonaqa5000_4gpu_3090.sh
```

入口先完成CPU环境/完整输入/配置检查，再单次调用vc submit：pdgpu-3090、4GPU、32CPU、128G、1node。
四个独立完整模型按index%4分题，各1250题；不为每层/span重复申请作业。
沿用镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1和已有mellow_c8204d8。
不安装依赖、不联网、不下载模型；SAMSONE_CONDA_ENV/RSMOL_CONDA_BASE可覆盖现有环境。

```bash
# 无资产参数预览，不提交
bash code/RSmol/run_samsone356m_angular_reasonaqa5000_4gpu_3090.sh --check-args
# CPU完整输入/资产预检，不提交（默认输入缺失时会准备）
bash code/RSmol/run_samsone356m_angular_reasonaqa5000_4gpu_3090.sh --preflight-only
```

常规提交包含CPU检查；生产checkpoint完整strict构造、BF16和3090验证在分配节点执行。
支持--checkpoint/--text-model-dir/--whisper-dir/--source-manifest/--manifest/--output-dir路径覆盖。
输入清单必须在owned output之外；源清单和新angular清单必须不同。

## 输出、恢复和CPU重算

输出根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_angular_reasonaqa5000_native_bf16_4gpu3090_v1
```

独立angular manifest：同名data目录/manifest.json。
作业日志在远程仓库code/RSmol/log/samsone356m_angular，提交报告打印实际日志及vc_args。
逐题进度看输出torchrun.log的ANGULAR_SAMPLE_DONE；四rank各自保存controls/model_report/progress/done及sealed samples.jsonl。
每题boundaries/NNNNN.pt和身份摘要JSON；合并last_token_states.npz、decisions.jsonl、row_map.json、raw_complete.json及run_config.json。
默认analysis_b2000_seed1234含curves.csv、mean_distance_matrix.csv、norms.csv、angular_distances.npz、
boundaries.json、bootstrap_boundaries.csv、analysis_report.json。
八类图各PNG/SVG：adjacent_all、adjacent_groups、span_curves、boundary_distance_matrix、
kneedle_diagnostics、bootstrap_boundaries、norm_and_relative_update、correct_incorrect_secondary。

```bash
tail -f /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_angular_reasonaqa5000_native_bf16_4gpu3090_v1/torchrun.log
cat /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_angular_reasonaqa5000_native_bf16_4gpu3090_v1/analysis_report.json
# 已合并结果仅CPU重算；不读模型/音频，不提交GPU
bash code/RSmol/samsone356m_angular/run.sh analyze --task reasonaqa
# 新bootstrap设置自动隔离统计子目录
bash code/RSmol/samsone356m_angular/run.sh analyze --task reasonaqa --bootstrap-repeats 4000
bash code/RSmol/samsone356m_angular/run.sh plot --task reasonaqa
```

中断后用相同参数和输出目录重复正式提交，只补缺题；不要并发提交同一输出。
逐题先原子保存状态再fsync journal；partial尾行备份后恢复，完整坏行、重复、错分片/进度/身份或坏缓存拒绝。
raw_complete后协调器跳过GPU提取；如只需统计直接用analyze，避免再次申请GPU资源。
修改统计代码可用新的--analysis-dir（必须位于本输出内）保留旧结果。
SUBMITTED只代表入队。最终看完整5000覆盖和analysis_report；缺绘图库明确返回PASS_NUMERIC_PLOTS_UNAVAILABLE。
无可靠拐点可以与数值计算成功同时出现。

## 本地验证

本地完整20/20 CPU验收通过、0skip（约208秒），包含真实四进程Gloo的合成5000题提取、完整覆盖合并、
完成再跑不新增采集、13题中断后只补7题、缓存/坏行/进度/身份拒绝；真实Bash入口与参数引用通过。
另用明确合成24题运行默认2000次bootstrap，八类共16份PNG/SVG导出并检查联系图，图轴覆盖L32。
验收脚本tests/validate_samsone356m_angular.py使用现有离线依赖，报告audit_reports/samsone356m_angular_validation.json。
CPU小32层真实Llama与短960维GQA/原生音频prefix验证属于明确测试夹具；完整生产配置另用meta库存检查。
四个CPU Gloo进程的模型/CUDA属性为显式夹具；不表示生产checkpoint或3090已经运行。
真实生产权重、音频、CUDA显存/吞吐及实测曲线需远程作业确认。未自动commit/push或提交GPU。
