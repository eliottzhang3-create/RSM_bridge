# T1 step-3000 完整续训：剩余第二轮恢复原始选项顺序

从原 `samsone356m_t1_nonloop_epoch2_permute` 复制隔离。原T1/schema491、旧run、已有评测和checkpoint均不改。
新包schema499 / `T1_RESUME3000_ORIGINAL_S2` / experiment_id `T1_RESUME3000_ORIGINAL`。
原生Samsone356M、32层各一次、0router/0memory/0新增参数。仅改变从源断点之后的数据选项视图与新输出身份。

## 固定来源与训练进度

默认完整源断点：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_145903033622755/formal/checkpoints/model--step-3000.ckpt
```

这次是full-state continuation：完整恢复model、四个具名AdamW组及全部moments/step/nextLR、scheduler游标、数据epoch/update游标和各rank Python/NumPy/Torch/CUDA RNG。
不重置Adam、seed、学习率或warmup，不重跑第一轮或已完成的第二轮部分。保持原seed1234；样本序列仍是第二轮 `randperm(seed+1)`，从相同位置继续。

| 原始N272824 / GBS128 | 数值 |
| --- | --- |
| 原总步数 / 每轮 | 4264 / 2132 |
| 恢复位置（零基） | epoch1 / update868 |
| 新执行步数 | 3001～4264，共1264次 |
| 源已完成的样本曝光（按游标推导） | 383928 |
| 本分支剩余曝光 | 161720 |
| 最后尾批 | 56 |

实际以源checkpoint中严格验证的geometry为准，新分支geometry必须完全相同。源3000之前的重排训练历史保留；源之后仅使用原manifest题目/选项/答案。

先按原T1生产者独立重建源合同：schema491/route/stage/完整recipe/代码身份、原两视图index seal、dataset seal、发布参考身份、assets、环境及geometry。
再调用原T1 checkpoint validator严格核全模型FP32/tie/冻结值、四组具名optimizer inventory/moments/nextLR、cursor和每rank RNG。`source_contract_491.json`固定原producer合同与代码身份，源从磁盘读取前后及CPU/GPU两次准入核bytes/SHA。
明确允许选择原run中的3000，即使原run另有4000/4264；不要求源目录最新，也不回写/裁剪原run的日志。

原发布权重 `models/Samsone/samsone_356m_model_bf16.ckpt` 仍作为已验证的离线构造和冻结参数参照，默认SHA保持；加载源断点后完整覆盖模型并恢复Adam与训练状态。
原T1的 `model.py` / `initialization.py` / `optimization.py` / native文本实现逐字节复制，保留既有BF16发布→FP32严格加载路径，不引入新的checkpoint构造器。

## 剩余数据与监督

继续只读原 `data/Mizar/s2_samsone_paths_filtered_v2`，无需重建原manifest或重新准备音频。
新分支索引从原manifest直接编码题干、原序choices、原标签与完整正确正文/EOS；不计算任何选项排列，不用重排后的gold，不按答案内容重新挑槽。
原生lowercase/ASCII/pruning/精确answer cue、SEP/audio50/SEP和答案mask保持。8192/no500/no截断；原Question/答案正文语义不变。
`original_view_plan.jsonl`逐行记录恒等映射和原gold，`index.json.option_order_audit`要求changed_rows=0、identity_rows=N。两视图均为同一原始文本，仅为保留原trainer的epoch接口。
source旧index_cache用于验证原断点身份；target新index_cache绑定原序视图及本分支代码。音频库存不随视图翻倍；CPU只metadata/text，不对全库音频stat/open/decode。

## 先完成staging，再开始训练

入口先在登录侧完成CPU准入，再通过vc向计算节点提交一个8卡任务。raw音频staging在该计算节点执行。
所有rank进入训练前，rank0启动原raw-byte Stager、等待全部复制完成并核copied数量与错误，随后全rank同步；之后dataset立即使用私有 `/dev/shm/samsone356m_t1_resume3000_s2_<token>`。
不会在复制未完成时用共享音频先训，不在staging失败后回退共享数据。模型恢复、原序探针和第一步梯度均在staging成功之后。
保留原逐文件源前后stat/目标size、去重文件库存、raw+32GiB余量、tmpfs/cgroup容量检查、owner-token和失败时先回收线程再清理。
日志先出现 `AUDIO_STAGING_READY`（training_started=false），随后 `AUDIO_READ_SWITCH`（job_tmpfs），才有训练更新；metrics.audio_read_mode必须local。

GPU新分支准入用恢复后的Adam moments/当前LR做最长原序micro4/GA4两次临时更新，之后还原model、完整optimizer、RNG及epoch，正式步数不增加。
此探针不使用旧重排合同的smoke报告；后续恢复本分支才核本分支smoke身份。

## 其他配置保持

8GPU×micro4×GA4=GBS128；FP32/dropout0/noAMP-TF32-Scaler/noKV/无激活checkpoint。
原Generation CE（micro有效答案EOS token均值，再实际micro/活跃rank均值），统一globalclip1、AdamW betas(.9,.999)/eps1e-8/foreach-fusedFalse。
Projector、全部32层和FinalNorm训练；Whisper/pooler eval、SEP、绑定embedding/head冻结。
四组LR/WD与原T1全4264步逐点相同：Projector峰3e-5、LM峰5e-5、矩阵WD.01/norm-bias0，末峰10%；从保存的step3000 nextLR继续cosine，warmup不重新开始。

## 提交与恢复

本地GitHub同步命令见 [交付说明](../samsone356m_t1_resume3000_original_delivery/README.md)。远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_t1_resume3000_original_3090.sh --check-args
bash code/RSmol/run_samsone356m_t1_resume3000_original_3090.sh
```

第一次直接执行新入口即可，默认已指向精确原T1 step3000。`--check-args`只预览；`--preflight-only`完整CPU准入但不提交vc。
默认pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。
新输出 `outputs/RSmol/samsone356m_t1_resume3000_original_fp32_2epochs_gbs128_s1lr_v1/formal_<timestamp>/formal/`，新log/index/job/tmpfs。
新输出必须为空且与源run分开。首次不要把原491断点作为本分支`--resume-checkpoint`；若同一文件挂载路径改变，可用`--source-checkpoint`明确指定，仍严格验原491/step3000内容身份。

staging和GPU探针成功后先写新schema499的 `model--step-3000.ckpt`，其模型/Adam/RNG与原source逐值一致，仅合同记录策略迁移。随后保存4000与最终4264（实际geometry动态）。
本分支中断时恢复其原outer内最新完整未完成快照：

```bash
bash code/RSmol/run_samsone356m_t1_resume3000_original_3090.sh \
  --resume-checkpoint /absolute/new_outer/formal/checkpoints/model--step-STEP.ckpt
```

fullresume仍严格绑定新schema499/route/stage/原序policy/原源身份/索引/代码环境，并检查最新快照；不把原491合同伪装成新合同，也不接受其他baseline/MeSH。
新metrics从3001起记录，不伪造前3000条日志。最终training_report区分源cursor推导的历史曝光、全部continuation曝光、本次attempt曝光及source lineage，完成条件为剩余尾段精确覆盖、总游标4264、冻结保持和最终完整checkpoint逐值重读。
两轮总体历史包含源已训练的重排前缀，不能称“整个第二轮从未重排”。旧evaluator未登记499，评测后续隔离适配。

## 验证范围

```powershell
python -B tests/validate_samsone356m_t1_resume3000.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_t1_resume3000_delivery.py
```

真实tiny32 Transformer/完整tokenizer/真实WAV/封存S2。双Gloo先用原491 trainer生成第二轮step4完整断点（六步微型geometry），再以499续训原序剩余两步并再次中断恢复；更新前全model/四组Adam/RNG逐值核对，实际raw staging/全rank本地读、原答案监督和空rank尾批覆盖。
另检查生产3000→4264的游标/全部LR、源码隔离、坏源身份/shape/moments/LR/RNG拒绝、源变化、journal前缀、probe全状态还原、staging失败阻断及真实Bash CPU零提交/成功一次8GPU mock vc。
发布构造及微型encoder/features/vc为明确夹具；未访问远程生产checkpoint或全库真实音频，未实测CUDA/NCCL/3090显存吞吐收敛准确率。本地PASS不表示生产GPU PASS。
