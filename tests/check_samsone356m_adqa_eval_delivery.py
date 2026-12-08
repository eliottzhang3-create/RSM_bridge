"""Finalize ADQA sync/report after a complete stable CPU acceptance run."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'code/RSmol/samsone356m_adqa_eval'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation=ROOT/'audit_reports/samsone356m_adqa_eval_validation.json'
    evidence=json.loads(validation.read_text(encoding='utf-8'))
    latest=evidence['latest']
    resource_update = latest['selected_tests']==['test_samsone356m_adqa_eval.EntryTests']
    duplicate_update = latest['selected_tests']==[
        'test_samsone356m_adqa_eval.DataTests','test_samsone356m_adqa_eval.ScoringTests',
        'test_samsone356m_adqa_eval.PipelineTests.test_three_full3000_duplicate_gold_and_public_line17_scoring_resume']
    required_count = 5 if resource_update else 11 if duplicate_update else 28
    if (latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=required_count or latest['skipped']
            or not latest.get('source_unchanged_during_run')):
        raise ValueError('requires stable complete28, targeted11 duplicate or targeted5 resource checks, no skips')
    full_runs=[r for r in evidence['validation_runs'] if r['status']=='PASS_LOCAL_CPU' and r['tests'] in (25,28)
               and r.get('source_unchanged_during_run')]
    if not full_runs:raise ValueError('complete ADQA CPU evidence missing')
    historical=full_runs[-1]
    if resource_update or duplicate_update:
        changed=[]
        for name,expected in historical['source_lf_sha256'].items():
            path=ROOT/name
            if hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=expected:changed.append(name)
        allowed={'code/RSmol/samsone356m_adqa_eval/arguments.py','code/RSmol/samsone356m_adqa_eval/submit.py',
                 'code/RSmol/run_samsone356m_adqa_eval_4090.sh','tests/test_samsone356m_adqa_eval.py',
                 'tests/validate_samsone356m_adqa_eval.py'}
        if duplicate_update:
            allowed.update(('code/RSmol/samsone356m_adqa_eval/data.py','code/RSmol/samsone356m_adqa_eval/scoring.py'))
        if set(changed)-allowed:raise ValueError('unrelated change since full validation: '+repr(changed))
        # Reconstruct the exact previously tested production source; numerical
        # model/data/scoring semantics must not change for this resource update.
        originals={
            'code/RSmol/samsone356m_adqa_eval/submit.py':(PACKAGE/'submit.py').read_text().replace('pdgpu-3090','pdgpu-4090').replace('single3090','single4090'),
            'code/RSmol/samsone356m_adqa_eval/arguments.py':(PACKAGE/'arguments.py').read_text().replace("common.ROOT/'run_samsone356m_adqa_eval_3090.sh', ",''),
            'code/RSmol/run_samsone356m_adqa_eval_4090.sh':(ROOT/'code/RSmol/run_samsone356m_adqa_eval_4090.sh').read_text().replace('# Compatibility entry: the shared submitter now requests one pdgpu-3090.\n','')}
        for name,text in originals.items():
            if hashlib.sha256(text.encode()).hexdigest()!=historical['source_lf_sha256'][name]:
                raise ValueError('resource change exceeds intended queue/identity edits: '+name)
    for name,expected in latest['source_lf_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=expected:
            raise ValueError('source changed after CPU validation: '+name)
    parents=json.loads((PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
    changed=[n for n,expected in parents.items() if sha(ROOT/n)!=expected]
    if changed:raise ValueError('protected source changed: '+repr(changed))
    before=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest()!=before['sha256']:
        raise ValueError('old RM bytes changed')
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_adqa_eval.py',
             ROOT/'tests/validate_samsone356m_adqa_eval.py',Path(__file__)]
    for p in pyfiles:ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    scripts=[PACKAGE/'run.sh',ROOT/'code/RSmol/run_samsone356m_adqa_eval_3090.sh',ROOT/'code/RSmol/run_samsone356m_adqa_eval_4090.sh']
    for p in scripts:subprocess.run([bash,'-n',str(p)],check=True)
    readme=PACKAGE/'README.md'
    blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    note='\n最终完整离线CPU验收 **25/25通过、0skip**，所有生产代码与入口在运行期间和交付时摘要一致。513份已有文件原字节保持，原RM全部字节前插保留。完整运行和开发期诊断见validation报告；交付语法/同步检查见delivery报告。\n'
    if '最终完整离线CPU验收 **25/25通过、0skip**' not in readme.read_text(encoding='utf-8'):
        with readme.open('a',encoding='utf-8',newline='\n') as stream:stream.write(note)
    marker='## 2026-12-08：交付Samsone356M delta/full/原发布三个checkpoint的ADQA3000完整评测'
    raw=(ROOT/'RM.md').read_bytes()
    if marker.encode('utf-8') not in raw[:10000]:
        entry=marker+'\n\n'+'''按用户批准计划隔离新增code/RSmol/samsone356m_adqa_eval/与run_samsone356m_adqa_eval_4090.sh。注册delta_reentry_sigmoid0/schema6/step8526/formal_20261207_225158600335252、full/schema1/step12789/formal_20261203_171653358432114及原models/Samsone/samsone_356m_model_bf16.ckpt，各ADQA eval3000，共三项，不搜索latest。Windows本地代码→GitHub→远程Linux权重/数据/音频/执行；未自动stage/commit/push、安装依赖或提交作业。513份既有源码/依赖/报告原字节保持。

delta/full分别直接调用既有samsone356m_suffix_kv_eval.runtime与samsone356m_s2_eval.runtime的对应model分支；original调用samsone356m_eval.runtime，原发布BF16逐值转FP32。保留训练checkpoint严格schema/route/recipe/geometry/实际step/完成游标[2,0]或[3,0]/初始化SHA/完整state/frozen checksum/绑定embedding-head校验，只加载模型，不恢复optimizer/scheduler/RNG或扫描S2。checkpoint加载和SHA期间检查文件变化，历史训练代码摘要仅溯源。delta原54逻辑位置/固定首遍Prefix KV/三独立Suffix历史/原增量回环公式和全部学得模块保持；full/original为32层单遍native cache。

默认data/ADQA/eval.jsonl，要求完整3000题/唯一ID、id/audio_path/question_text/answer/multi_choice，支持2～5原序选项；保留原行序与全部额外metadata。GT必须唯一对应候选，重复空选项/坏字段/行数/路径越界/缺空音频明确失败，不过滤补抽。audio_path相对于ADQA根，保留eval_audios前缀，不重复拼接。CPU只读metadata及音频原字节SHA/长度身份，不解码全库。catalog持久化相对路径，避免login/GPU挂载别名不同误判；当题实际路径独立resolve并核对内容。all只准备一次共用catalog，各模型一次CPU完整加载和全3000原生prompt准入；相同catalog和prompt token摘要传计算节点复核，不要求首次ADQA已有成功参考结果。

推理与MMAR相同：FP32/batch1/eval/inference_mode/seed1234/无AMP或TF32、SoundFile各声道16k后mono/首30s或补480000/Whisper50及两个learned SEP、原固定Question+a)..e)选项序及Samsone规范化/精确 answer: 、无题后EOT/固定256padding/额外reply-only或chat指令、HF greedy单beam/cache/max100/EOS0/原decode-strip。GT不传generate；正常每题音频编码投影一次。首题仍prefill+两增量对完整重算atol/rtol1e-4和top1相同，并比较有无观察的完整token/text/prefix；原后端逐步层/cache/finite及异常清理保持。delta沿用Question/Options完整BPE offset边界和参考decoder1000宽保护，不套训练500上限或截断评测。

独立本地Top1评分版本adqa_choice_exact_text_or_explicit_label_v1遵循公开ADQA选项正文规则，不冒称运行官方脚本，也不使用MMAR词集合匹配。原始回复/IDs原样journal；解析仅response和choices，不读GT，接受strip/casefold/空白归一后的完整候选、独立a～e标签、或一致的标签加完整正文。标点保留、无模糊子串/语义匹配；标签正文冲突/字母歧义/多答/额外解释/未知/空答均计错，固定3000分母。predictions保存原文/解析原因/GT/正确性，CSV为question,answer原候选正文；无效输出保留空answer并csv_submission_ready=false，绝不按GT/随机补选项。报告正确数/百分比/解析与空答统计及2～5选项分组，无官方字段不编造MMAR分类。

三个独立pdgpu-4090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1；all共申请3卡，或target delta_reentry_sigmoid0/full/original分别提交。共同数据失败零vc，模型/提交失败独立记录继续其它目标。check-args无ML/资产/提交，preflight-only只CPU；CPU score只读完整保存结果/身份/checksum，不需音频权重或ML依赖，写rescore_<policy>子目录。默认输出outputs/RSmol/samsone356m_adqa_eval_fp32_v1/model/run/step/adqa，原发布为original/released/released/adqa；log/samsone356m_adqa_eval独立。沿用逐题fsync/checksum/输出锁/身份拒绝/partial先备份/同命令补缺，完整3000后不再生成，只重新准入评分。PASS只代表完整有效流程；分数和CSV有效性单独报告。

最终完整离线CPU25/25通过、0skip，生产代码/入口运行前后和交付摘要相同。真实小native32/学得delta54、完整官方BPE与34111head、真实WAV前端/HF generate/三个后端对原MMAR生成和cache完整重算、EOS/max100/异常清理、实际schema1/6及BF16原发布加载/错误schema-route-recipe-frozen拒绝、三模型prompt token一致/无gold输入通过。三个3000合成JSONL真实解析/60%固定参考/空答和冲突完整分母、各13+2987中断及partial补跑、完整续跑不生成、坏行/progress/身份/提交catalog-token变拒绝、跨挂载根目录相同内容catalog一致、实际Bash参数链/每模型一次CPU/失败独立/无ML预览及CPU重评通过。开发期验证和诊断记录保留在audit_reports/samsone356m_adqa_eval_validation.json，不将未稳定源码运行作为最终证据。

沙箱拒读现有SoundFile后获准沙箱外离线验证，无联网安装；测试仅本地已有依赖，torchaudio ABI适配仅测试进程。音频features/encoder、原生产初始化准入、环境、vc/conda是明确夹具；未读取远程ADQA或生产checkpoint/CUDA，不声明真实分数/显存/吞吐通过。README/sync_files/validation/delivery随包交付；用户本地审阅清单git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_adqa_eval_4090.sh all。最终须evaluation_report PASS、rows_completed3000、scoring PASS/total3000。RM仅前插，原全部字节保持并核验SHA。


'''
        (ROOT/'RM.md').write_bytes(entry.encode('utf-8')+raw)
    delivery=ROOT/'audit_reports/samsone356m_adqa_eval_delivery.json'
    sync=set(parents)
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    sync.update(p.relative_to(ROOT).as_posix() for p in [*pyfiles,*scripts,validation,delivery,ROOT/'RM.md',PACKAGE/'sync_files.txt'])
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n',encoding='utf-8',newline='\n')
    new_files=[*pyfiles,*scripts,readme,PACKAGE/'parent_sources.json',PACKAGE/'rm_before.json',PACKAGE/'sync_files.txt']
    for p in new_files:
        if b'\r\n' in p.read_bytes() or any(line.rstrip()!=line for line in p.read_text(encoding='utf-8').splitlines()):
            raise ValueError('LF/whitespace error: '+str(p))
    checks=dict(status='PASS',python310_ast_files=len(pyfiles),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),
                protected_files=len(parents),old_rm_bytes=before['bytes'],sync_paths=len(sync))
    output=dict(status='CODE_READY_CPU_VALIDATED',checks=checks,acceptance={k:v for k,v in latest.items() if k!='source_lf_sha256'},
        historical_full_validation={k:v for k,v in historical.items() if k!='source_lf_sha256'},
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in new_files},
        production=dict(dataset='REMOTE_ADQA_NOT_RUN',checkpoints='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        constraints='Windows local code -> GitHub -> Linux remote assets/execution. No automatic stage/commit/push/install/submission.')
    delivery.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    missing=[n for n in sync if not (ROOT/n).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sorted(sync))+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored sync: {missing}; {ignored.stdout}')
    subprocess.run(['git','diff','--check','--','RM.md',*[str(p.relative_to(ROOT)) for p in new_files]],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':main()
