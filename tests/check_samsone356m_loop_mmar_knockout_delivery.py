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
    assert validation['status']=='PASS_LOCAL_CPU' and validation['tests']==20 and validation['skipped']==0
    assert validation['source_unchanged'] and validation['test_sources_unchanged']
    source=arguments.source_identity();assert source==validation['source_sha256']==real['source_sha256']
    assert real['status']=='PASS_REAL_MMAR995_METADATA_AND_BPE' and real['rows']==995
    changed=[p for p,h in protected['files'].items() if sha((ROOT/p).read_bytes())!=h];assert not changed,changed
    identical=[name for name in ('__init__.py','gold.py','paths.py') if
        (config.PACKAGE/name).read_bytes()==(common.ROOT/'samsone356m_attention_knockout'/name).read_bytes()]
    assert len(identical)==3
    test_files=set(ROOT.glob('tests/*samsone356m_loop_mmar_knockout*.py'))
    for f in [*config.PACKAGE.glob('*.py'),*test_files]:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    files=set(arguments.source_files())|test_files|{ROOT/'RM.md',config.PACKAGE/'README.md',config.PACKAGE/'sync_files.txt'}
    files.update(ROOT/'audit_reports'/('samsone356m_loop_mmar_knockout_'+key+'.json') for key in ('protected','real_inputs','validation','delivery','native_revision_before'))
    (config.PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(p.relative_to(ROOT).as_posix() for p in files))+'\n',encoding='utf-8',newline='\n')
    rm=ROOT/'RM.md';before=rm.read_bytes();assert sha(before[-protected['rm_bytes']:])==protected['rm_sha256']
    heading='## 2026-12-10：Loop/MMAR移除字母指令，仅原生answer题面；明确字母评分定义'
    if a.update_rm and not before.decode('utf-8-sig').startswith(heading):
        entry=f'''{heading}

用户明确要求今后不再做额外letter指令版本，只使用最正常的原问题/原序选项及原生 answer: cue。本轮落实到新samsone356m_loop_mmar_attention_knockout：删除INSTRUCTION常量和追加指令的分支，只按原生规范化后追加精确' answer: '，包含最后空选项时的尾部空白也对齐原公开prompt builder。以后新增/后续实验均遵循该偏好；历史结果及旧Full/ADQA/Gate源码不追溯改写或删除。

明确当前准确率是下一个token的选项字母a/b/c/d等有效原槽logit argmax；概率、NLL也是字母集合内计算，不是完整选项文本序列log likelihood，也不是自由生成答案再评分。本轮仅改题面，未擅自改为全文评分。protocol增加native prompt_mode和score_scope说明；五阶段/三gate边界/56逻辑层k9/两路径/14整遍组合、127条件及MMAR995题都保持。

新protocol schema和默认输出/输入命名空间改为samsone356m_loop_mmar_attention_knockout_fp32_k9_step12789_native_v2，防止混入已运行的旧指令题面。远程提交命令仍bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar。旧指令Full的compare现在明确拒绝，只有匹配原生题面的Full结果才允许配对；不自动修改/重跑Full。reference_cohort只保留995 ID/顺序/类别/5排除/metadata/scorer身份，去掉旧Full baseline数值，不能把题目清单一致当成题面一致。

完整离线CPU20/20通过、0skip，{validation['seconds']:.2f}秒，生产与测试源码稳定。新增纯原生prompt对公开builder/原生tokenizer逐值一致、无instruction来源、空中间/末尾槽原编号保持；旧实际Full letter指令对照拒绝、匹配native Full夹具完整65条件准入与错ID拒绝。原真实小56逻辑层独立QKV/RoPE/FFN/gate数值、共享层三遍命中、跨界k9、实际schema2恢复、WAV公开prefix、生产960维15:5GQA、freshworker启动/13条件中断续跑、完整995×127合成编排/126365记录/零新增前向、CPU图/paired统计/单卡Bash与mock vc继续通过。真实MMAR995完整原生分词通过，prefix宽{real['widths']['min']}～{real['widths']['max']}，旧995题身份保持。生产权重/CUDA/3090尚未运行，完整cohort分数与GPU/vc均为明确测试夹具；无安装联网或实际提交。

旧{len(protected['files'])}份来源原字节保持，README/sync_files/validation/real_inputs/delivery已更新，保留全部历史验证记录。最终源码{source}。本轮无stage/commit/push。RM仅前插，以下原{len(before)}字节完整保留并核SHA。


'''
        assert rm.read_bytes()==before,'RM changed concurrently; retry'
        rm.write_bytes(entry.encode('utf-8')+before);assert rm.read_bytes().endswith(before)
    after=rm.read_bytes()
    delivery=dict(status='PASS_LOCAL_DELIVERY',source_sha256=source,source_files=len(arguments.source_files()),sync_files=len(files),
        tests=validation['tests'],seconds=validation['seconds'],protected_files=len(protected['files']),changed_protected_files=changed,
        identical_copies=identical,task_start_rm_preserved=sha(after[-protected['rm_bytes']:])==protected['rm_sha256'],
        rm_before_bytes=len(before),rm_before_sha256=sha(before),rm_after_sha256=sha(after),
        conditions=127,rows=995,formal_forward_count=126365,window_width=9,prompt_mode=config.protocol()['prompt_mode'],score_scope=config.protocol()['score_scope'],
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',vc='NOT_RUN'),
        submit='bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar',
        git_actions='No staging/commits/push by this chat; shared workspace may have external actions')
    common.write_json(ROOT/'audit_reports/samsone356m_loop_mmar_knockout_delivery.json',delivery)
    assert all(f.is_file() for f in files),'missing sync inventory path'
    print(json.dumps(delivery,ensure_ascii=False))


if __name__=='__main__':main()
