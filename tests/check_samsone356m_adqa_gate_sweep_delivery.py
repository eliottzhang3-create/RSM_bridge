"""Dependency-light final inventory check and optional append-only RM entry."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--update-rm',action='store_true');a=parser.parse_args()
    sys.path.insert(0,str(ROOT/'code/RSmol'))
    from samsone356m_adqa_gate_sweep import config
    from samsone_stage1 import common
    def digest(content):return hashlib.sha256(content).hexdigest()
    validation=json.loads((ROOT/'audit_reports/samsone356m_adqa_gate_sweep_validation.json').read_text(encoding='utf-8'))['latest']
    real=json.loads((ROOT/'audit_reports/samsone356m_adqa_gate_sweep_real_inputs.json').read_text(encoding='utf-8'))
    protected=json.loads((ROOT/'audit_reports/samsone356m_adqa_gate_sweep_protected.json').read_text(encoding='utf-8'))
    assert validation['status']=='PASS_LOCAL_CPU' and validation['tests']==15 and validation['skipped']==0
    assert real['status']=='PASS_REAL_ADQA3000_METADATA_AND_PROMPTS' and real['rows']==3000
    source=config.source_identity();assert source==validation['source_sha256']==real['source_sha256']
    changed=[p for p,h in protected['protected'].items() if digest((ROOT/p).read_bytes())!=h]
    assert not changed,changed
    tests=set((ROOT/'tests').glob('*samsone356m_adqa_gate_sweep*.py'))
    for p in [*config.PACKAGE.glob('*.py'),*tests]:ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    paths=set(config.source_files())|tests|{ROOT/'RM.md',config.PACKAGE/'README.md',config.PACKAGE/'sync_files.txt'}
    paths.update(ROOT/'audit_reports'/('samsone356m_adqa_gate_sweep_'+p+'.json') for p in ('protected','validation','real_inputs','delivery'))
    (config.PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(p.relative_to(ROOT).as_posix() for p in paths))+'\n',encoding='utf-8',newline='\n')
    rm_path=ROOT/'RM.md';before=rm_path.read_bytes()
    assert digest(before[-protected['rm_before_bytes']:])==protected['rm_before_sha256'],'task-start RM history changed'
    heading='## 2026-12-09：交付ADQA第三遍gate五点干预与真实尾部配对曲线'
    if a.update_rm and not before.decode('utf-8-sig').startswith(heading):
        entry=f'''{heading}

按用户最终确认只做ADQA完整3000题，指定Loop concat-gate formal_20261204_162009193873395/model--step-12789.ckpt；第三遍gate仅五点0、0.5G3、G3、G3+0.5(1-G3)、1。隔离新增code/RSmol/samsone356m_adqa_gate_sweep/及run_samsone356m_adqa_gate_sweep_3090.sh。仍Windows本地核心代码→用户GitHub同步→远程Linux数据/权重/GPU；本次未stage/commit/push、安装依赖、访问远程或实际提交作业。

复用既有schema2完整strict恢复与原356M发布初始化，含学习后共享gate、projector、冻结原值与绑定embedding/head。每题/每题面固定同一完整H2/C3/原G3张量，不用均值替代；前两遍gate不变，第三遍全有效位置包括SEP/audio/文本统一干预。G3点直接保留原训练gate融合输出H3，0点精确H2、1点精确C3。共享13+3×12=49 block后五分支各执行完整L26～32、final RMSNorm和34111真实head，共84 block/题面；保持原全局因果mask/RoPE，no-cache，无逐层lens或训练。首12原序题learned点另做原训练no-cache和cached-prefill对照，额外前向独立计。

NATIVE和LETTER两题面分别输出曲线，各题只经原公开前端编码一次音频并复用本模型两SEP/audio prefix。FP32/eval/inference_mode/batch1/seed1234/无AMP/TF32。原序3000、原2～5槽、空槽及重复GT集合全部保留；gold概率求和、任一正确槽top1计对。报告margin、选项归一化熵、完整词表熵/label mass、稳定logsumexp gold-group NLL；NATIVE也是受限选项字母读出，不冒称原生自由生成或官方准确率。本轮不生成完整答案，不跑Full/MMAR，不依赖已删除旧输出。

每条件相对learned逐题paired，10000次seed1234点态95%CI，正确→错误harm/错误→正确repair/两者对/两者错及组内描述；不把结果分组或测试集最优点当泛化证明。横轴明确有序干预而非标量gate；另画实际gate均值和每题均值5～95%分布。自动出native/letter六指标曲线、差值曲线、gate图各PNG+SVG，完整per_question.csv30000行、curve_metrics.csv、summary和analysis_report。

每个题目×题面×gate条件fsync/checksum，完整30000条；中断后只补缺失尾部读出，共享状态重算，半行先备份，完整坏行/身份/顺序/覆盖错误拒绝。source规范LF/CRLF、完整JSON配置表示与冲突键检查，避免旧id2label误拒绝；不放宽真实字段差异。音频只完整相对路径/存在/非空/边界，不做全库hash或预解码。数值误差仅诊断，概率求和一ulp偏差不拦截；full/label任一top1对照异常标REVIEW_REQUIRED，shape/NaN/Inf/参数变化仍失败。

一个pdgpu-3090/1GPU/8CPU/32G/1node作业含两题面五条件。原镜像/mellow_c8204d8保持，CPU环境/数据/完整模型/全题面准入后释放模型再vc，GPU复核六类绑定。远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_adqa_gate_sweep_3090.sh adqa；check-args纯预览、preflight-only仅CPU。默认outputs/RSmol/samsone356m_adqa_gate_sweep_fp32_step12789_v1/adqa/loop。提取后自动CPU分析；若分析失败可单独bash code/RSmol/samsone356m_adqa_gate_sweep/run.sh analyze，不重跑GPU。需EXTRACTION_PASS/3000题/30000条件和ANALYSIS_COMPLETE，并查看scientific_status。

最终离线CPU15/15通过、0skip，{validation['seconds']:.2f}秒，真实小native32/eager及SDPA、完整BPE/34111head、五路独立原生尾部、实际学习gate、精确端点、GT盲性、不变Parameter/权重、960维15:5GQA库存与gate、schema2真实序列化strict恢复、真实WAV公开前端及hooks异常清理通过。完整合成3000题/30000条件生产编排、17条后中断续跑、完成零新读出、实际fsync小样本/partial备份/坏行、JSON配置身份/LF源、无ML预览/CPU分析导入、实际Bash入口及mock vc资源通过。首轮Windows路径往返误拒绝已修复，失败历史保留。模型/GPU准入及完整cohort概率/vc为明确夹具，测试不代表生产分数。

真实本地ADQA3000 metadata与两套完整分词审计通过（{real['seconds']:.2f}秒），metadata SHA {real['metadata_sha256']}；native宽67～311、letter75～319，75重复候选、eval_0371空槽及四个多gold ID完整保留。此审计只metadata/tokenizer及必要路径stat，不读取音频内容、不加载权重。最终源码{source}，既有{len(protected['protected'])}份执行来源原字节保持。未运行远程checkpoint/CUDA/3090，不宣称实际数值/显存/吞吐已验收。README/sync和validation/real_inputs/delivery交付。本次仅前插，以下原{len(before)}字节RM历史完整保留并核SHA。


'''
        assert rm_path.read_bytes()==before,'RM changed concurrently; retry'
        rm_path.write_bytes(entry.encode('utf-8')+before)
        assert rm_path.read_bytes().endswith(before)
    after=rm_path.read_bytes()
    report=dict(status='PASS_LOCAL_DELIVERY',source_sha256=source,source_files=len(config.source_files()),sync_files=len(paths),
        validation=validation,real_inputs=dict(status=real['status'],rows=real['rows'],seconds=real['seconds']),
        protected_previous_files=len(protected['protected']),changed_previous_files=changed,
        task_start_rm_suffix_preserved=digest(after[-protected['rm_before_bytes']:])==protected['rm_before_sha256'],
        rm_before_this_check=dict(bytes=len(before),sha256=digest(before)),rm_after_sha256=digest(after),
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        remote_command='bash code/RSmol/run_samsone356m_adqa_gate_sweep_3090.sh adqa',
        outputs='outputs/RSmol/'+config.NAMESPACE+'/adqa/loop',
        note='This chat made no git staging/commits/push. Shared workspace may have external commits.')
    target=ROOT/'audit_reports/samsone356m_adqa_gate_sweep_delivery.json';common.write_json(target,report)
    assert all(p.is_file() for p in paths),'sync inventory has missing files'
    print(json.dumps(dict(status=report['status'],source_files=report['source_files'],sync_files=len(paths),tests=validation['tests'],
        rm_history_preserved=report['task_start_rm_suffix_preserved']),ensure_ascii=False))


if __name__=='__main__':main()
