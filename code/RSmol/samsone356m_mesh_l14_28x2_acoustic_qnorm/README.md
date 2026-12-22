# MeSH L14–28 R2M5：逐选项token的RMSNorm Query声学检索

从 `samsone356m_mesh_l14_28x2_epoch2_permute` 复制隔离，保留原发布356M直接S2两轮和T2第二epoch重排。
新schema496 / MESH_L14_28_ACOUSTIC_QNORM_DIRECT_S2 / experiment_id=ACOUSTIC_QNORM。
32物理/47逻辑：L1–13 → 共享L14–28两遍 → L29–32 → 一次FinalNorm/head。原五槽六router保留。

## 声学分支及注入合同

每段音频同一次冻结Whisper Tiny最后层输出1500×384：原生Pool30→50×384→原生Projector保持；新增带有效长度mask的Pool10→150×384作为K/V。
原50-token路径仍使用原pooler及其原all-valid输出mask，保持发布实现的音频前缀。
新增150位置不拼入LM序列，不增加LM上下文长度，不新增memory slot/gate/时间或分段位置编码/额外loss。

令V1为Core1直接输出，X2为其原MeSH Write/Read后的入口：

```text
Q = Linear960→128(RMSNorm(V1[option tokens]))
K = Linear384→128(F150)
V = Linear384→128(F150)
E = concat_heads(softmax(Qh Kh^T / sqrt(32) + audio_mask) Vh)
delta[option tokens] = Linear128→960(E)
Core2_input = original_X2 + delta
write_1 query = original_X2, value = Core2_output
read_final query = original_X2
```

4heads×32；RMSNorm沿960hidden轴FP32计算、eps1e-5、可学习gamma全1、无bias。四投影均无bias，Q/K/V Xavier uniform、输出投影全零，所有分支dropout0。
新增345024参数=Q122880+K49152+V49152+O122880+RMSNorm960；加原六router28830，相对发布累计373854。
Query保留到Core1的梯度，不detach。每个选项标签和正文token独立Query；Question/Audio/SEP/answer cue/真实答案/padding不直接注入，不做候选token之间的额外混合。
第二遍write_1/read_final保留未注入X2为query；新增信息先经Core2，再由MeSH写入并影响Coda。

真实有效长度从SoundFile重采样→mono→首30秒/右补480000过程的mask取得；Whisper编码帧有效数ceil(valid_samples/320)。每10帧池化只平均有效帧，最后不足10帧按有效数量归一化，完全空bin不参加检索。零有效音频失败，避免全mask softmax。
原Whisper本身忽略输入mask，输出已上下文化；新mask只排除检索中的补零尾部位置，不声称有效表示完全不受尾部上下文化影响。
多音频按原段顺序独立生成150位置与mask，再按原sample assignment组装，batch之间隔离；原LM前缀保持1+51*N段位置。未增加段编码，因此不声称已显式学习跨段先后关系。当前S2为单录音训练，接口/本地测试覆盖多段；MMAU-Pro正式评测需后续隔离适配。

## 两轮文本及监督

仅原 `data/Mizar/s2_samsone_paths_filtered_v2`，不换ADQA-v3，不重建/改写原manifest。CPU准入自动构建新实验私有索引。
第一epoch原序，第二epoch严格复用T2/母本的seed1234+dataset seal+sample_key确定的24种排列（含恒等），gold按原槽逆映射，完整正确答案正文及EOS保持。
原post/pre tokens、response mask、metadata摘要、permutation_plan及统计与母本一致；索引额外为两视图保存逐token option_ids，-1表示非选项。
位置从结构化question/choices和存储input追踪字符归属，经过同native lowercase/空白/ASCII/重复符号处理，再用完整prompt BPE offsets对齐；不靠搜索a)标签猜边界，不分段重新tokenize。
不读取gold来决定Query；答案正文即便含重复选项文字也不进入选项mask。边界歧义明确失败，不改prompt或静默跳题。
原audio50/SEP/精确answer cue/完整答案EOS监督、context8192/no500/no截断保持，原音频及staging库存不翻倍。

## 初始化与训练

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，前后bytes/SHA、完整strict继承发布BF16值至FP32，才注册fresh原router和声学模块。
不读项目Stage1或旧495最终4264，不恢复来源optimizer/scheduler/RNG；新Adam/schedule/seed1234/step0。
冻结Whisper/pooler eval、SEP和绑定embed-head；Projector/全部32层/FinalNorm/六router/新增五个声学参数张量训练。
新增初始化fork_rng保持母本RNG。输出投影零时初始logits/loss及共有参数裁剪前梯度与母本一致。新增O梯度参加统一globalclip，所以第一次Adam更新不要求等于母本。
初始Q/K/V/RMSNorm任务梯度为零是预期；当有效声学位置只有一个时，softmax恒1，Q/K/RMSNorm任务梯度仍可为零。梯度验收要求存在、FP32、有限，不强迫这些张量首步非零；全部旧角色的原非零检查保留。

两轮/8GPU×micro4×GA4=GBS128，逐轮randperm(seed+epoch)，无放回/不补齐/不丢尾/不跨轮拼尾。
动态2*ceil(N/128)总步、ceil5%linearwarmup+cosine；历史N272824对应2132/轮、4264总步、214warmup、尾56、545648曝光。

| 参数组 | 起始 | 峰值 | 最终 | WD |
| --- | --- | --- | --- | --- |
| Projector decay/no-decay | 1e-6 | 3e-5 | 3e-6 | .01/0 |
| LM32/FinalNorm decay/no-decay | 1e-6 | 5e-5 | 5e-6 | .01/0 |
| 全六routers | 1e-6 | 1e-4 | 1e-5 | 0 |
| 声学Q/K/V/O | 1e-6 | 2e-4 | 2e-5 | .01 |
| 声学RMSNorm gamma | 1e-6 | 2e-4 | 2e-5 | 0 |

共七具名AdamW组，betas(.9,.999)/eps1e-8/foreach-fusedFalse，原共有组全4264 LR逐点相同。
原Generation CE：rank-local micro有效答案EOS token均值→实际micro/活跃rank均值，GA/DDP后统一globalclip1，非有限失败。
FP32参数/激活/梯度/moments，dropout0/noAMP-TF32-Scaler/noKV-noactivation checkpoint。七组Adam及所有新参数均被完整checkpoint库存验证。

## 提交及恢复

Windows本地代码→用户GitHub→远程Linux资产/GPU，同步清单和Git命令见 `../samsone356m_mesh_l14_28x2_acoustic_qnorm_delivery/README.md`。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_qnorm_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_qnorm_3090.sh
```

check-args标准库零资产预览，preflight-only完整CPU且零提交；正常CPU准入成功后一次vc。
默认pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。首次不传resume，无需另准备manifest。
CPU仅metadata/text准入、不重扫全库音频stat/open/decode。原SoundFile逐声道16k→mono→首30秒/右补480000→Whisper前端保持。
shared-first后台raw staging，全部完成后optimizer边界全rank统一切换；原32GiB余量/owner-token/先回收线程再清理保持。
GPU实际micro4GA4两临时更新最长两轮视图探针覆盖Adam moments后还原模型/RNG/epoch，不自动降batch或精度；实际显存与吞吐待远程。

route=`samsone356m_mesh_l14_28x2_acoustic_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1`，其中s1lr为继承命名，训练仅S2。
独立 `outputs/RSmol/<route>/formal_<timestamp>/formal/`、log/index_cache/job和 `/dev/shm/samsone356m_acoustic_qnorm_s2_<token>`。
历史N最终formal/checkpoints/model--step-4264.ckpt，实际步数以准入geometry为准。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_qnorm_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

仅本schema496/route/stage/完整声学-范围-seed-policy/代码数据环境发布身份、原outer最新完整未完成快照可恢复。恢复所有已学声学参数及gamma、六router、七组Adam moments/nextLR、游标和各rank RNG；不重置O/gamma，不重抽第二轮排列。
拒旧495/T2或缺新参数/错组库存/LR断点。每1000及warmup/轮边界/末步保存，三个关键+最近两普通；完成须2N覆盖/冻结保持/最终完整checkpoint逐值重读和training_report PASS/TRAINING_PASS。
本轮交付训练。旧evaluator不支持新声学上下文或schema496，不直接用于新模型；后续需独立适配。

## 验证范围

```powershell
python -B tests/validate_samsone356m_acoustic_qnorm.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_acoustic_qnorm_delivery.py
```

真实tiny32 MeSH/完整tokenizer/真实WAV/封存S2/双Gloo完整trainer，独立RMSNorm-4头检索及完整MeSH方程/全梯度/eager-SDPA、零O母本logits-loss-共有梯度一致、仅候选注入/原router入口/未来因果、单编码native50/masked150/部分有效bin/多音频隔离、两个epoch重排与token保持/不读GT定位、七组LR/权重衰减/完整恢复、最长probe/raw staging及实际Bash mock接口通过。
另有真实Whisper Tiny四层384宽结构与native feature extractor的单编码50/150测试，权重为本地随机夹具；主训练测试使用显式raw1500 encoder/features夹具，不冒充生产预训练Whisper值。
报告 `audit_reports/samsone356m_acoustic_qnorm_validation.json`（保留历史）及_delivery.json，最终交付核当前源码和原文件保护。
未读取远程生产权重/全库真实音频，未执行CUDA/NCCL/真实vc，显存吞吐收敛和准确率未实测。本地PASS只表示所列验证，不是生产GPU PASS。
