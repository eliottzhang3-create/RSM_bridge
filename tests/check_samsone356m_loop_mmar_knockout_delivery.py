"""Final source/inventory/history checks; RM update is append-only at the front."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--update-rm',action='store_true');a=p.parse_args()
    sys.path.insert(0,str(ROOT/'code/RSmol'))
    from samsone_stage1 import common
    from samsone356m_loop_mmar_attention_knockout import arguments,config
    sha=lambda b:hashlib.sha256(b).hexdigest()
    protected=json.loads((ROOT/'audit_reports/samsone356m_loop_mmar_knockout_protected.json').read_text(encoding='utf-8'))
    validation=json.loads((ROOT/'audit_reports/samsone356m_loop_mmar_knockout_validation.json').read_text(encoding='utf-8'))['latest']
    real=json.loads((ROOT/'audit_reports/samsone356m_loop_mmar_knockout_real_inputs.json').read_text(encoding='utf-8'))
    assert validation['status']=='PASS_LOCAL_CPU' and validation['tests']==18 and validation['skipped']==0
    assert validation['source_unchanged'] and validation['test_sources_unchanged']
    source=arguments.source_identity();assert source==validation['source_sha256']==real['source_sha256']
    assert real['status']=='PASS_REAL_MMAR995_METADATA_AND_BPE' and real['rows']==995
    changed=[p for p,h in protected['files'].items() if sha((ROOT/p).read_bytes())!=h];assert not changed,changed
    identical=[name for name in ('__init__.py','gold.py','spans.py','paths.py') if
        (config.PACKAGE/name).read_bytes()==(common.ROOT/'samsone356m_attention_knockout'/name).read_bytes()]
    assert len(identical)==4
    test_files=set(ROOT.glob('tests/*samsone356m_loop_mmar_knockout*.py'))
    for f in [*config.PACKAGE.glob('*.py'),*test_files]:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    files=set(arguments.source_files())|test_files|{ROOT/'RM.md',config.PACKAGE/'README.md',config.PACKAGE/'sync_files.txt'}
    files.update(ROOT/'audit_reports'/('samsone356m_loop_mmar_knockout_'+key+'.json') for key in ('protected','real_inputs','validation','delivery'))
    (config.PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(p.relative_to(ROOT).as_posix() for p in files))+'\n',encoding='utf-8',newline='\n')
    rm=ROOT/'RM.md';before=rm.read_bytes();assert sha(before[-protected['rm_bytes']:])==protected['rm_sha256']
    heading='## 2026-12-10：交付Loop/MMAR 56逻辑层k9两路径注意力敲除'
    if a.update_rm and not before.decode('utf-8-sig').startswith(heading):
        entry=f'''{heading}

用户确认改为k=9、不做k=1，标明五阶段/三次gate/跨循环实际范围，其余沿用计划并授权复制隔离实现。新增code/RSmol/samsone356m_loop_mmar_attention_knockout/及run_samsone356m_loop_mmar_attention_knockout_3090.sh。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/音频/GPU。本次未stage/commit/push、安装依赖、联网、访问远程或实际提交作业；旧Full/训练/ADQA/Gate实现不修改。

固定原Loop concat-gate formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt，复用既有schema2完整strict恢复与原356M发布初始化，保留完整LM/projector/学得shared gate、冻结原值/checksum与绑定embedding/head。不恢复optimizer/scheduler/RNG或扫描训练库。FP32/eval/inference_mode/batch1/seed1234/无AMP/TF32，native32/960/MLP2560/15:5GQA/34111头。正式用共享只读权重的原训练RecurrentDecoder无cache前向，不复制整GPU模型、不改物理layer_idx。

实际56次调用按逻辑编号，五阶段1～13 front、14～25 pass1、26～37 pass2、38～49 pass3、50～56 tail；core三遍共用物理14～25，gate在逻辑25/37/49后，final norm一次。hook计实际attention调用并核物理schedule，物理14的逻辑14/26/38分别命中，不一并敲三遍。全局token位置/RoPE不按遍偏移，gate在干预后自然重算，不冻结或强制gate、不跳过循环。

两路径audio_to_options(query全部非空原槽标签/分隔/正文，key音频1～50不含SEP)、options_to_answer(query最后prompt位置预测首字母，key全部选项)。不先喂GT/答案；全15头pre-softmax负无穷，剩余连接正常归一化，baseline与KO统一显式4D SDPA/no-cache。每路径中心1～56、k9只在整网1/56裁剪，跨gate/阶段范围原样保留。例如L25窗口21～29、L37窗口33～41、L49窗口45～53；记录每条件完整logical/physical/stage映射、segments、跨界列表和实际宽度，pass1+3等不连续组合不按start/end外包络误敲。

MMAR1000沿用旧Full唯一合法GT规则保留995、排除5，不补样/不按表现筛题。reference_cohort.json封存用户回传Full995 ID/顺序/类别、排除ID/source_index及metadata/scorer SHA并强制匹配；Signal43/Perception404/Semantic411/Cultural137。原问题/原序选项+letter指令、原生规范化/精确answer cue/完整BPE offsets保持，空槽保留编号不入选项softmax；GT只评分不参与mask。每题本模型原公开音频前端编码一次，prefix供全部条件独立完整前向复用，不累积KO状态/KV。音频仍SoundFile各声道16k→mono→首30s或补480000→Whisper50/两SEP，不做全库hash或预解码。

baseline1+两路径各56滑窗+两路径各7个整遍组合=127条件/题，995题126365次正式56层前向，首题诊断另计。整遍集合1/2/3/12/13/23/123单独标pass_set，不混入k9曲线。主准确率KO-baseline pp、次正确概率变化，10000次seed1234逐题paired点态95%CI，两者都有区间；存correct→wrong/wrong→correct、正确margin、稳定NLL、选项熵、label mass和全部候选logits/probs。旧margin是top1-top2，本包命名top_two_gap，另设gold_margin。类别和baseline正误组描述，重复canonical路径补cluster，不把窗口效果相加当联合因果或把点态CI当全曲线同时区间。

每条主图分别PNG/SVG，含准确率差值、正确概率差值和56×56实际窗口覆盖图，五阶段色带、三gate红虚线、跨阶段空心点及边界裁剪清楚。另有三遍中心物理层对齐图（明确k9跨界不能称只敲某遍）和整遍组合图，完整window_metrics/window_ranges/逐题候选/summary/report。可选compare只读旧Full k9分析导出，核MMAR/FP32/题面/metadata/scorer/995 ID顺序类别audio及995×65 raw，Loop56和Full32分横轴同纵尺度，不强行对齐同名数字；另存两模型baseline四类分组。旧analysis-only导出不含完整权重/token IDs，报告保留此独立复核限制，不改写/重签旧输出，未传Full目录时新实验完全自包含。

单pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8，非旧八卡/torchrun。CPU功能环境/metadata/scorer/全部token/完整strict模型准入后才vc，节点协调器CPU复核后启动一个freshworker，Torch导入前绑定唯一可见卡；GPU复核完整JSON稳定身份、source/checkpoint/state/manifest等。每条件checksum/fsync/partial先备份/同身份补缺/完整后零新前向保持。native2D/repeat/null/末层/restored数值仅诊断无新增阈值，top1变化标REVIEW_REQUIRED，正式shape/finite/轨迹/参数/身份/覆盖错误失败。

最终离线CPU18/18通过、0skip，{validation['seconds']:.2f}秒，生产源码与测试源码运行期间稳定。真实小native32/完整BPE/34111头与学习gate、独立显式QKV/RoPE/softmax/FFN/门控、跨界两路径/全部整遍组合/三遍分别命中/GT盲性/末层性质/异常hooks清理、schema2真实序列化strict恢复、真实WAV公开prefix、生产meta及实际960维15:5GQA独立公式通过。实际freshworker进程绑定/13条中断/续跑/完整零新前向，完整995×127合成编排/126365记录/partial备份/完整校验/CPU八文件图、Full32/Loop56比较图、真实旧Full995×65导出只读核验、默认10000paired统计/JSON键身份/实际Bash单卡资源与mock vc通过。大cohort测试的日志持久性用首13条和小样本真实fsync，余下采用显式测试快速append；生产持久化不因此改变。

真实MMAR1000→995 metadata和完整BPE审计通过，与旧Full ID顺序/排除/类别一致，prefix宽73～253，metadata SHA {real['metadata_sha256']}；本地音频仍tar，未解码/核远程存在，不冒称已完成音频或生产权重/CUDA/3090验收。GPU/完整cohort logits/vc与原发布初始化准入是明确夹具。首次开发验证15项断言全过但运行期间仍收尾修改，source_unchanged=false而判FAILED并保留历史；最终以上18项源码稳定运行作为交付依据，未放宽正式校验。旧{len(protected['files'])}份来源原字节保持，gold/spans/paths/init四份复制文件原字节相同。最终源码{source}。

README/sync_files和validation/real_inputs/delivery交付。用户同步后远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar；check-args纯预览，preflight-only仅CPU。默认outputs/RSmol/samsone356m_loop_mmar_attention_knockout_fp32_k9_step12789_v1/loop/mmar，完成自动CPU分析，需experiment_report PASS/rows995/conditions127与worker126365条且检查scientific_status。可单独run.sh analyze mmar重画，compare mmar --full-analysis-dir指定旧Full analysis目录，不重跑GPU。RM本次仅前插，以下原{len(before)}字节完整保留并核SHA。


'''
        assert rm.read_bytes()==before,'RM changed concurrently; retry'
        rm.write_bytes(entry.encode('utf-8')+before);assert rm.read_bytes().endswith(before)
    after=rm.read_bytes()
    delivery=dict(status='PASS_LOCAL_DELIVERY',source_sha256=source,source_files=len(arguments.source_files()),sync_files=len(files),
        tests=validation['tests'],seconds=validation['seconds'],protected_files=len(protected['files']),changed_protected_files=changed,
        identical_copies=identical,task_start_rm_preserved=sha(after[-protected['rm_bytes']:])==protected['rm_sha256'],
        rm_before_bytes=len(before),rm_before_sha256=sha(before),rm_after_sha256=sha(after),
        conditions=127,rows=995,formal_forward_count=126365,window_width=9,
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',vc='NOT_RUN'),
        submit='bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar',
        git_actions='No staging/commits/push by this chat; shared workspace may have external actions')
    common.write_json(ROOT/'audit_reports/samsone356m_loop_mmar_knockout_delivery.json',delivery)
    assert all(f.is_file() for f in files),'missing sync inventory path'
    print(json.dumps(delivery,ensure_ascii=False))


if __name__=='__main__':main()
