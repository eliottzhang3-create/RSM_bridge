# Samsone356M S2：L10～18全文本、L20～28 Options＋Answer各两轮delta循环

独立路线`samsone356m_s2_l10_18x2_l20_28x2_delta`，从`samsone356m_s2_l18_28x3_delta_reentry_sigmoid0`复制训练/初始化/恢复基础，复用原delta路线的完整prompt Question/Options offset切分，以及三段拼接。当前为Options＋Answer第二段循环的v2版本。Windows本地只维护代码，经用户GitHub同步至远程Linux；生产权重、封存S2、音频及GPU均在服务器。来源保护摘要见`parent_sources.json`。原有训练/评测及共享vendor保持。

## 层号、顺序和冻结范围

层号1-indexed含端点；代码stage1为`layers[9..17]`，stage2为`layers[19..27]`：

```text
L1～9：完整序列单遍
L10～18：第一轮完整序列；第二轮仅音频之后的全部文本
          保存本区间第一轮每层音频KV，第二轮只读复用
          拼接第一轮音频出口与第二轮文本出口
L19：完整序列单遍
L20～28：第一轮完整序列；第二轮仅Options＋answer cue＋完整答案/EOS
          保存本区间第一轮每层音频＋Question的Prefix KV
          拼接第一轮音频/Question出口与第二轮Options/Answer出口
L29～32：完整序列单遍
一次final norm → lm_head → 完整答案/EOS CE
```

两轮均指首轮＋一次回环，循环单位是完整Transformer block，含Attention和FFN；共50次block/Attention/FFN及一次final norm。L19在两段之间只执行一次。第二段第一轮输入是第一段完成重组并经过L19后的完整输出，不使用第一段保存的KV或潜状态替代它。

| 区间 | 第二轮只读Prefix | 第二轮新算目标区 |
|---|---|---|
| L10～18 | SEP/audio50/SEP固定52位 | Question＋Options＋answer cue＋完整答案/EOS |
| L20～28 | SEP/audio50/SEP＋Question | 第一个Options token起，含全部Options＋answer cue＋完整答案/EOS |

第二段从**第一个Options token**开始，答案提示及首个答案预测位也在循环区。只对完整答案与EOS计算loss，Options及提示仍label=-100。按完整原生prompt的offset与规范化Question全文定位真正Question/Options边界；不能分别分词片段或按题中任意`a)`/冒号猜切点，验证拼回IDs完全相同。该切分实现与原Suffix delta路线逐字保持。

## 每段独立delta-reentry与出口

对j=stage1/stage2，Uj1是本段入口的目标区，Yj1是本段第一轮出口的目标区：

```text
Delta_j = Yj1-Uj1
Uj2 = Uj1 + sigmoid(beta_j)*RMSNorm_j(Linear_j(Delta_j)) + e_j
Yj2 = 本段九层第二轮(Uj2 | 本段第一轮各层Prefix KV)
本段出口 = concat(本段第一轮Prefix出口, Yj2)
```

两段各有独立的W960×960/no bias、RMSNorm、beta和step向量。W初始化单位阵，RMSNorm gamma1/eps1e-5，beta logits[1,1,960]为0/effective0.5，e[1,1,960]为0。残差累加在首轮输入U，不是将首轮输出Y再叠一次；RMSNorm在投影之后。每段一次回环，无第三轮参数、出口门控或首末输出混合。第二段Prefix仅跳过第二轮，第一轮所有token仍正常处理。

每段第一轮逐层保存该层原生post-RoPE Prefix K/V，切片clone保留autograd并隔离存储，严禁detach或no_grad。第二轮每层新建独立单次update容器，只拼`[本段本层首轮Prefix,本次第二轮目标KV]`，KV总宽仍L，不含首轮目标KV，不原地append累积。不跨区间、batch、forward持有缓存。生产decoder仅保留标量/整数诊断，不在模型或checkpoint保留计算图/KV。

音频encoder和projector每样本仍各执行一次。只冻结原参数，不截断经过冻结Transformer的梯度；projector和前面LoRA可通过两段固定KV及残差路径获得梯度。

## 模型、LoRA和参数量

完整strict加载`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`并逐tensor转FP32后装适配器。配置/BPE仅用于构造，不下载基础模型权重覆盖Samsone。保留32不同物理层、hidden960/MLP2560/15:5GQA/原RoPE/34111裁剪词表和embedding-head绑定。

全部32层七投影`q/k/v/o/gate/up/down`有primary LoRA r16/alpha32/dropout0。L10～18七投影额外独立stage1_loop，L20～28七投影额外独立stage2_loop，均r16/alpha32/dropout0.05。每次前向为Base＋当前唯一LoRA，后轮不叠加primary；未循环层只有primary。每层/bank参数对象独立。A Kaiming、B全0。

primary初始化按原delta母本的W构造及旧两loop A临时抽样顺序保持；第二套W和新增stage banks在fork CPU RNG中构造，不移动primary的抽样序。临时张量立即释放、不注册、不入optimizer/checkpoint。所有primary与安装后全局CPU RNG逐值匹配母本，实际r16小几何也核验；不声称新增loop A与旧r8匹配，或不同计算图的训练dropout mask一致。

冻结原32层基础矩阵/原norm、final norm、embedding/绑定head、Whisper/pooler、SEP；训练projector全量含LayerNorm/drop0.5、全部LoRA和两套回环参数。原Parameter对象及tie保持。

| 可训练组成 | 参数量 |
|---|---:|
| 全32层primary LoRA | 8,683,520 |
| L10～18 stage1_loop | 2,442,240 |
| L20～28 stage2_loop | 2,442,240 |
| 两套W/RMSNorm/beta/e | 1,848,960 |
| projector | 1,292,160 |
| 总计 | **16,709,120** |

## Batch、位置与监督

```text
[固定52位SEP/audio/SEP] [Question 左填充] [Options＋answer cue＋完整答案/EOS 右填充]
```

固定音频边界52，统一Options起点`options_prefix_length=52+max_question_len`。真实token顺序不变，position_ids=(mask.cumsum(-1)-1).clamp_min(0)跳过音频之后的上下文pad，各段各轮直接切首遍的原全局position/RoPE，循环不增加角度偏移。物理cache_position按原物理切片索引，用于缓存宽度；与排除pad的真实RoPE位置明确区分。

所有前向标准因果，Prefix有效位只对位于其后的目标可见；早token不能看未来gold。有效query屏蔽pad key，pad query仅自身dummy，block/回环入口/final norm后pad清零。真实序列上限500，分段填充批宽独立上限1000，不截断。

封存`s2_samsone_paths_filtered_v2`原StrongAC直接答案＋AVQA、原schema/问题选项答案一致性校验/选项序/原规范化和完整BPE保持。复用完整原生tokens，完整答案如`a) <option>`加恰好单EOS0监督，其余labels=-100；EOS/PAD同0按mask区分。head仅监督前驱位置计算34111完整词表CE；micro监督token mean→实际GA mean→活跃rank mean；尾批无补样或丢弃，空rank零贡献，无CoT补库。

## 训练配方、保存与恢复

8×pdgpu-3090/64CPU/256G/1node；原镜像/mellow_c8204d8/Transformers4.54.1；micro2×GA4×8=GBS64，2epochs/seed1234。全FP32参数/前向/梯度/AdamW moments，无AMP/TF32/GradScaler/activation checkpoint。

| 参数组 | 学习率 | weight decay |
|---|---|---:|
| projector矩阵 | 首次2e-5，无warmup，cosine到最后2e-6 | .01 |
| projector norm/bias | 同projector | 0 |
| LoRA与两套回环W | 首次1e-6，ceil5% warmup到1e-4，cosine到最后1e-5 | .01 |
| 新增回环norm/beta/e | 同其他可训练参数 | 0 |

AdamW betas(.9,.999)/eps1e-8，四个非空组、每个Parameter唯一入组，归约后全部可训练参数clip1。对应组LR逐update与原母本完全一致。N按seal计算；若272824则4263步/轮、共8526/warmup427、末批56，半轮保存2132/4263/6395/8526，保留4份。

原SoundFile各声道16k→mono→首30s或右补480000→Whisper50。CPU准入只seal/stat/tokens，不全库音频解码/hash。保留shared-first后台去重原字节tmpfs staging、全量唯一音频＋32GiB余量、全部完成后更新边界切换、producer回收后按owner token清理；新前缀`samsone_s2_dual_delta_356m_`。

独立route/output/index为`samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v2`，log独立。schema12绑定两段轨迹/Prefix范围/Options起点及独立回环模块；保存完整模型/projector/primary和stage LoRA、两回环、具名AdamW/moments、分组LR/游标/各rank RNG及代码数据初始化环境合同。拒绝原答案区v1/schema11以及旧schema6/8/9/10或其他route。首次原发布模型重新训练；恢复仅接受同路线同合同原outer root最新完整未完成checkpoint，metrics先备份再回退。

`dual_stage_diagnostics_rank0_last_micro`分别报告两段目标有效token数、U/Y/delta/投影/归一化/门控更新RMS、beta及W离单位阵的距离，另有50block/Attention/FFN、每段9层缓存。它是rank0最后micro局部统计，不是全局均值。最终两轮覆盖、冻结值、完整checkpoint重读及原字节staging全部成功才training_report PASS/TRAINING_PASS。

## 同步和提交命令

本地仓库根目录由用户审阅提交：

```bash
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l10_18x2_l20_28x2_delta/sync_files.txt
git diff --cached --stat
git commit -m "Update Samsone356M second-stage recurrence to options and answer"
git push
```

服务器RSLAM根同步并提交，CPU完整准入后只提交一次8卡3090作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh
```

预览不读资产、不提交；preflight-only只CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh --preflight-only
```

恢复用本路线原outer root下最新完整checkpoint，RUN/STEP替换成实际值；首次不传resume：

```bash
bash code/RSmol/run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v2/formal_RUN/formal/checkpoints/model--step-STEP.ckpt
```

## 验收范围

离线入口`tests/validate_samsone356m_dual_delta.py`，完整28项及交付摘要在`audit_reports/samsone356m_dual_delta_{validation,delivery}.json`。检查独立显式七投影/RMSNorm/QKV/原RoPE/因果softmax/两段delta/出口拼接的前向和全部可训练梯度、FP64独立回环、真实960维15:5GQA/MLP2560/projector/两段反向、生产meta库存和primary/RNG对齐；50层调用/FFN/原位置/一次norm、L19桥接、各段只读本段缓存及梯度、新容器/总长、跨段stale KV与detach负对照；Options及首字母预测位参与、batch-vs-single/pad扰动/未来gold不泄漏、原生token与标签EOS/500与1000长度保护/音频一次、schema12错误合同/bank/gate/frozen/LR拒绝、全LR曲线/尾批、CPU准入/Bash预览/一次vc/CPU失败零提交和owner清理。

两rank真实Gloo CPU运行生产trainer两轮含空rank尾批，连续与轮内/轮边界恢复对比完整模型、AdamW、scheduler、游标和每rank Python/NumPy/Torch RNG。真实小native32/Whisper4、完整原BPE和真实WAV前端；合成mel/S2、生产初始化准入与GPU/vc/conda为明确夹具。本地CPU不代表生产权重/CUDA/NCCL/3090显存吞吐、收敛或真实评分通过。后续生成评测需要schema12及两段递归缓存专用适配；旧评测器不能直接使用。
