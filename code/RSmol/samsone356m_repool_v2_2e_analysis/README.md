# RePool V2 2E主研究、V2-A归因与2E→4E纵向分析

本包从已交付的 `samsone356m_repool_v2_internal_analysis` 隔离复制扩展。原8528版、训练代码和旧输出保持；本包默认4264，新协议/缓存/结果目录独立。所有GPU推理提交计算节点单3090、FP32、batch1、无AMP/TF32/KV。MMAR1000为主、MMAU test-mini1000复现。本地只维护代码，经用户GitHub同步，真实权重/数据在远程。

## 模型和出口

| key/panel | 精确run | step | 范围 |
|---|---|---|---|
| v2a/main,restore | formal_20261224_182514223426759，init214_restart_v2 | 4264 | 原RQ1–RQ4及A独有新增实验 |
| v2b/main,restore | formal_20261224_152844107469485 | 4264 | 原RQ1–RQ4 |
| v2c/main,restore | formal_20261224_171031235615635 | 4264 | 原RQ1–RQ4 |
| v2a/longitudinal | 同一A run | 8528 | Early/Full/Off/Donor全部K顺序及Full−Off层级诊断 |
| mesh/reference | formal_20261223_002652361309614，schema495 | 4264 | Early/Full全部K顺序，优先CPU导入已有结果 |

目标路径均严格从原registry产生，`main --check-args`打印三条用户指定4264完整路径；A调用 `samsone356m_joint4_v2a_init214_eval.runtime`，B/C调用 `samsone356m_joint4_v2bc_eval.runtime`，495调用 `samsone356m_mesh_permute_acoustic_eval.runtime`。完整恢复目标权重，不恢复训练状态或重置P2/Gate。4264是原四epoch任务的2E边界，加载器保留其phase2-local0/cursor[2,0]合同。

A需保留原初始化214：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_142747646616607/formal/checkpoints/model--step-214.ckpt
```

B/C及495需原发布 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。A额外214历史使其与495不是相同初始化的单因素对照。

所有分析取实际 ` answer: ` 最后空格处的候选字母logits，不提供GT后缀、不混用正式生成准确率。Early=`Read(M1,Rf(original X2))`后真实L29–32 Coda和一次FinalNorm；Off在相同最终权重下关闭新增残差、仍执行第二遍L14–28和Coda。Early不是早期训练权重，也不能单独归因为第一遍Core。

## 保留与新增实验

原RQ1六条件全部K个循环移位：Early/Full/Off/branch-only Donor/Coarse/Query-Donor。正确原生50token及第一遍保持；Donor差分使用自己的P2(new)−P2(native)；Coarse保窗口均值与mask。Query-Donor无合法独立来源/相同K/有效Query支持配对时明确不适用。

原RQ2在1000题原序：Fixed-Fusion及Frozen-Gate、Mean/Unit Gate、3个Shuffle Gate及范数匹配。B保留Head-Mean与3种Attention/Value错配；C保留Detail/Relevance四格和300题单分支Shuffle。C Mean/Unit会清零中心化Relevance，Uniform只关闭Detail。

原RQ3正常Full−Off直接记录Core2 L14入口、L18/22/25/28、FinalRead、L32 preNorm和FinalNorm后；Audio/Question/Options正文/Answer cue及SEP/label/format，范数/方向/RMSNorm、候选差分Gram/分子分母/R、write/read重叠和恒等式。零能量R未定义，不当作0或1。

原RQ4每数据集固定来源分层300题，三个模型共用，不读答案或模型输出：L18/22/25/28后Off→Full恢复Audio/Options正文/Answer/all，联合Options+Answer、反向替换及self端点。1000题OA2四格保留。只报绝对accuracy/NLL/margin变化，不使用近零分母恢复率。

**A配对错乱**：在融合前对有效Options的检索分布A做全部K_active−1非恒等循环置换，β、Question和正常Gate固定；增加最终残差范数匹配。Joint同步置换β和A，所有映射检查分支恒等，每题Joint-1真实续算Core2/Coda。空正文只在有效支持内置换。每题先平均置换，不当独立样本。保存实际注意力/增量扰动；β近均匀或各区域检索相似时，无损不能当作未学会对应关系。

**A时间错位**：定义 `d=γ[P2(Cnew)−P2(Cnative)]`，在P2之后操作。Full=`g_j d_j`；旧Shuffle Gate=`g_pi(j) d_j`；新Time-Detail=`g_j d_pi(j)`；新Time-Entire=`g_pi(j) d_pi(j)`。三者共享1701/2903/4517映射，只在同段同有效帧数窗间交换，Padding不动，记录移动比例。原始版和NormMatched伴随版均保存；Entire原始版保整个增量集合与范数。记录入口尺度/夹角/RMSNorm距离，不把分布扰动误写成纯语义证据。

**A正常融合诊断**：全部K视图保存内容/显示位置对齐β、实际Query token长度、KL和Gate统计；原序增加同输入下P2−P1输出偏移，不把P2(new)−P2(native)混作参数偏移。保留学得参数尺度，不冒充历史梯度。

新增干预均在完整1000题原序，合并A主任务以共用第一遍；其余循环视图只跑原RQ1并采正常融合诊断。不会保存全部1000题的完整第一遍隐藏状态。恢复仅保300题远程状态。

## 任务和执行顺序

共有6个2E main、6个2E restore、2个A4E longitudinal。495两个reference先CPU导入，完全匹配则零GPU；只有缺失/不兼容时补GPU题目和视图。因此14个GPU任务，最多另2个reference补跑。每个 `pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node`；CPU准入全部成功、进程释放模型后才调用vc。助手不自动Git或远程提交。

本地桥仓库根审阅并同步：

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_repool_v2_2e_analysis/sync_files.txt
git diff --cached --stat
git commit -m "Add RePool 2E attribution and V2-A mechanism analyses"
git push
```

远程先提交6个2E主任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh main --check-args
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh main --preflight-only
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh main
```

main完成后，检查并提交恢复：

```bash
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh pack main --diagnose
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh restore --preflight-only
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh restore
```

此时音频encoder缓存已准备好，可CPU导入两个495结果：

```bash
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh reference --task mesh_mmar_reference
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh reference --task mesh_mmau_reference
```

默认寻找旧loop-depth的r2_permute_correct和MMAU的mesh_correct目录，MMAU兼容旧v1和修复长度版命名空间。非默认位置用 `--legacy-results-dir /实际任务目录/具体run/step-4264`，参数给任务目录，不是tar或总根。

CPU导入会逐题校验旧报告/配置/完整journal SHA、record SHA、模型身份、实际波形/mask/features、P1/encoder指纹、prefix、BPE及原出口。旧校准不导入，使用新共同五折重新拟合。CPU导入不执行Transformer；成功为PASS，缺失或不一致为NEEDS_GPU（退出码2），已有完整题保留。只对相应任务补单卡：

```bash
# 仅在对应CPU导入显示NEEDS_GPU时执行，沿用相同legacy路径参数：
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh mesh_mmar_reference
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh mesh_mmau_reference
```

补跑仍会导入相同题中的可复用视图，只计算不兼容视图的Early/Full。已有完整参考输出重进不会执行Transformer。不要将失败/损坏的旧源换名强行放行。

A4E轻量任务可独立提交；没有旧8528分析输出时：

```bash
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh longitudinal --check-args
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh longitudinal --preflight-only
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh longitudinal
```

若上一版8528 main已经完整PASS，用以下命令**替代**上面的longitudinal提交以复用旧结果：

```bash
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh longitudinal \
  --legacy-4e-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_repool_v2_internal_analysis_step8528_fp32_v1
```

它仍分配2个单卡任务用于严格加载和可能缺失的视图；输入一致时导入4条件及层级诊断，只补便宜的P1/P2输出投影诊断，不重复Core。旧源完整性失败明确报错，不能当作缺失后悄悄重算。已存在normal原序β可用于2E/4E比较；旧4E非原序β未保存时不会伪造，2E的全部顺序β仍完整采集。

可选 `--frontend-cache-root /旧结果根/_frontend_cache`：只有完整输入、encoder和执行环境指纹一致的raw缓存复用；P1缓存另按权重绑定。不能跨权重复用prefix或状态。相同checkpoint已完成视图不因“同run”就套用另一step。默认新缓存独立。

逐项入口如 `v2a_mmar_main`、`v2b_mmau_restore`、`v2a_mmar_longitudinal`。不要与批量入口重复提交。首次不要提交all，restore需要对应main先PASS。

可选计算节点smoke（与formal隔离）：

```bash
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh main --smoke-rows 2
# smoke主任务完成后：
bash code/RSmol/run_samsone356m_repool_v2_2e_analysis_3090.sh restore --smoke-rows 2
```

## 汇总、归因和回传

```bash
# 6个主任务完成后可先汇总：
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh summarize main
# 全部研究任务及reference就绪后：
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh summarize all
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh compare all
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh pack all --diagnose
bash code/RSmol/samsone356m_repool_v2_2e_analysis/run.sh pack all
```

4E尚未完成时，`compare all --without-4e`可先出2E归因表；完成后再执行默认compare更新。默认compare要求4E完整。

CPU汇总包括五出口表、原序及题等权K顺序Accuracy/raw NLL/Full共同温度NLL/独立条件温度辅助、margin/置信度/熵/纠正破坏/预测翻转/顺序JS-TV。来源与Donor依赖组件共同五折，5000次配对组件bootstrap；温度固定后区间不含重拟合T或训练seed不确定性。机制家族同时区间保留，Shuffle先题内平均。

严格Accuracy保留全部题，无唯一目标题按既有口径保守计分；目标NLL、Rank和固定竞争候选分析只使用唯一目标题，另保留文本等价正确率。条件资格不足、近零范数匹配未定义或Query支持不足都报告实际覆盖，不补零冒充有效干预。

`cross_analysis/<all|mmar|mmau>/`提供：

- 精确涨分分解 `AFull−MFull=(AEarly−MEarly)+[(AOff−AEarly)−(MFull−MEarly)]+(AFull−AOff)`，逐题校验。NLL转成负损失得分，不能将Off保留差异单独归为初始化。
- MeSH/A Full四格变化，以及新增正确题的Early/Off/Donor/3次Gate打乱反事实标签。标签可重叠，案例描述不作筛选后显著性结论；总体配对区间来自完整题集。
- A2E Early margin共同五组、各模型自身Early辅助分组及两者Early均错共同题集。另保存正确项Rank，明确修正/破坏分母不同。
- 竞争候选固定为2E Early或2E Off的最强错误项；4E仍用同一候选。Full−Off、Donor−Off、Full−Donor原始及同一2E温度margin，候选内容对齐。
- 2E→4E精确分解 `Full4−Full2=(Off4−Off2)+[(Full4−Off4)−(Full2−Off2)]`，同时比较Early、顺序稳定性和分支内容优势。主NLL固定2E Full温度，独立4E校准作辅助。每期内部Full−Off层级几何再比较，不直接把跨checkpoint隐藏向量相减解释为信息流。
- 各层候选差分R、P2/P1同输入输出偏移、β先验KL、Gate方差和注入尺度均可从compact结果复查；没有历史梯度或多seed时不声称识别训练退化原因。

默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_repool_v2_2e_analysis_step4264_fp32_v2
```

结果包：`samsone356m_repool_v2_2e_analysis_all_results.tar.gz`。只包含绑定核验后的compact科学产物、参考复用证明及CPU汇总，排除音频、权重、frontend/raw、prefix、全hidden、`_state_cache`。**restore前不能删除main的300题 `_state_cache/`**。逐题fsync/checksum支持续跑，代码/输入改变后不能强行混写旧目录。最终HTML在结果回传后本地生成，夹具分数不当科学结果。

本地验收使用真实tiny32、原producer RePool与独立干预方程，以及明确的合成1000题统计/运维夹具。无远程生产权重或实际3090执行，不声称已验证生产显存、吞吐或准确率；正式CPU准入和worker原生对照保留。见交付的validation/delivery审计。
