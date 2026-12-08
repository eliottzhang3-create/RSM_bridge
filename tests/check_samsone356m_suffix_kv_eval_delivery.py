"""Finalize sync manifest and verify preserved sources, syntax and CPU evidence."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'code/RSmol/samsone356m_suffix_kv_eval'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation=ROOT/'audit_reports/samsone356m_suffix_kv_eval_validation.json'
    report=json.loads(validation.read_text(encoding='utf-8'))
    latest=report['latest']
    if latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=21 or latest['skipped'] or latest['selected_tests']!=['test_samsone356m_suffix_kv_eval']:
        raise ValueError('requires the final complete local CPU suite with no skips')
    for name,expected in latest['source_sha256'].items():
        actual=hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        if actual!=expected:raise ValueError('source changed after successful CPU run: '+name)
    parents=json.loads((PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
    changed=[n for n,expected in parents.items() if sha(ROOT/n)!=expected]
    if changed:raise ValueError('protected source changed: '+repr(changed))
    before=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest()!=before['sha256']:
        raise ValueError('old RM bytes were changed')
    marker='## 2026-12-08：交付Samsone356M两条L18～28 Suffix三遍最终step8526的MMAU/MMAR评测'
    raw=(ROOT/'RM.md').read_bytes()
    if marker.encode('utf-8') not in raw[:10000]:
        entry=marker+'\n\n'+'''按用户确认计划隔离新增code/RSmol/samsone356m_suffix_kv_eval/及run_samsone356m_suffix_kv_eval_4090.sh。精确注册delta_reentry_sigmoid0/schema6/formal_20261207_225158600335252与suffix_kv_lora/schema5/formal_20261207_153305552219468，均为原route下formal/checkpoints/model--step-8526.ckpt；分别MMAU test-mini1000/MMAR1000，共四项，不扫描latest。Windows本地代码→GitHub→远程Linux资产和执行；未自动stage/commit/push、安装依赖或提交远程作业。492份母本、训练和依赖原字节摘要保持。

先strict原发布Samsone356M转FP32、安装对应原训练结构、strict覆盖完整训练state，再仅适配推理cache。核对注册schema/route/AdapterConfig及精确公式/两轮recipe/按实际N重算geometry/8526及最终[2,0]/合同自身checksum/初始化SHA/全部state键形状类型有限值/冻结值与checksum/embedding-head三别名和Parameter绑定/加载后逐值相同。历史训练源码SHA及S2 seal仅溯源；不读取训练全库或恢复optimizer/scheduler/RNG。checkpoint加载及SHA期间检测文件变化。

P为SEP/audio50/SEP/Question，推理S仅原序Options/精确answer cue/已生成token；无gold输入。完整原生prompt一次BPE，按question字段和offset确定边界，拼回ID与原公开API相同，Question内a)不误切。CPU逐题预检split/长度，坏边界或跨token明确失败，不截断过滤。首题原训练decoder的+2-token完整重算参考沿用其1000批宽保护，不新增训练500-token准入；记录具体题号。

32物理层、54次block；L1～17一次，L18～28首遍完整primary，第二/三遍只Suffix各loop_t2/t3，L29～32及final norm一次。每题cache经HF标准past_key_values携带split，32个primary槽和22个独立Suffix槽；后者只保存本遍Suffix历史，并共同引用首遍11层只读已RoPE Prefix KV，attention时拼接。原physical layer_idx和Parameter保持，各pass复用原global RoPE位置，后续新token逐54逻辑位置增量；音频每题编码/投影一次。delta直接复用原U+sigmoid(beta)*RMSNorm(W*(S-U))+e、保存上一U/S、直接S3；suffix复用原S+W*RMSNorm(S)+e及S1+raw_alpha*(S3-S1)，使用全部学得参数，不重置初始化值或改变alpha范围。

评测外层沿用原LoopedQwen/原生FP32协议：batch1/eval/inference_mode/无AMP或TF32/seed1234、SoundFile各声道16k后mono/首30s或补480000/Whisper50/两SEP、原题和选项顺序/原规范化/精确 answer: 、题后无EOT或固定256padding、HF greedy单beam/cache/max100/EOS0、原decode/strip，生成原文直接原官方evaluation.py。MMAU Parquet物理顺序/官方ID/WAV优先bytes回退，MMAR metadata原序/空槽编号保持；空答计1000分母，不跳题。复用成功原生1000题reference的题面/选项/prompt/实际音频内容身份及metadata/scorer/协议核对，默认原134M FP32，可显式原356M成功reference-root。

首题prefill+两增量对未改训练decoder完整重算，保持atol/rtol1e-4及top1一致并保存max差异；另核对有无观察完整生成ID/原文/prefix/token。正式每步审计54层/三互斥bank/两reentry/一次norm/有效KV长度和Prefix来源/有限FP32 logits；异常finally清理hook和bank。逐题fsync/checksum、输出锁/身份拒绝/partial备份和同命令补缺沿用；完整1000后不重新生成，只重新准入及官方评分。

两模型各两项、每项pdgpu-4090/1GPU/8CPU/32G/单节点、原镜像/mellow_c8204d8/TF4.54.1，四项同时申请4卡。参考_3090旧入口实际也为4090，此次明确新入口_4090。all默认四项；--model delta_reentry_sigmoid0或suffix_kv_lora各两项，mmau/mmar加单模型各一项。每模型CPU完整加载一次，再分别任务准入后vc；失败独立记录并继续其它任务。check-args无Torch/资产/提交，preflight-only只CPU。输出根samsone356m_suffix_kv_eval_fp32_step8526_v1/model/run/step-8526/benchmark，log/samsone356m_suffix_kv_eval独立。

完整离线CPU21/21通过、0skip。真实小native32/eager和SDPA/非零LoRA及非平凡W/norm/beta/alpha、多长度6步增量和分块对原训练完整重算；Prefix只读/三Suffix独立、实际bank/RoPE/仅Suffix形状、因果与各学得参数影响、完整官方BPE/34111head/真实WAV前端/HF公开生成/EOS及max100/异常清理、生产meta库存及真实960维15:5GQA/cache通过。真实schema5/6序列化及错route/公式/配置/游标/geometry/frozen/tie/dtype拒绝、恢复再cache顺序和冻结保持、4×1000合成题原官方scorer/空答分母/完整续跑、两路线13+987 partial恢复/参考音频冲突、JSON身份round-trip、实际Bash四任务参数/无资产无Torch预览、CPU每模型一次/失败零vc及其它任务独立继续通过。

首轮21项19过，2个公开生成夹具缺正式构造器的EOS/PAD绑定；补齐测试夹具并明确真实BPE下max100的非EOS tied-head构造后定向2/2及最终完整21/21通过，历史失败保留在audit_reports/samsone356m_suffix_kv_eval_validation.json。生产模型公式及容差未因此放宽。现有torchaudio被Windows沙箱拒读后获准沙箱外离线验收，无安装联网；音频features/encoder、生产初始化准入、环境/seal/vc/conda为明确夹具。未加载远程生产checkpoint/CUDA，不声明4090显存吞吐或真实分数通过。

README/sync_files及独立validation/delivery报告随包交付；本地用户审阅sync_files后git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh all提交四项。可先all --check-args或all --preflight-only。最终完成须evaluation_report PASS、rows_completed1000、official_evaluation PASS及reported_rows1000。RM仅前插，原全部字节保持并核验SHA。


'''
        (ROOT/'RM.md').write_bytes(entry.encode('utf-8')+raw)
    readme=PACKAGE/'README.md'
    note='\n最终完整离线 CPU 验收 **21/21通过、0skip**。首轮两个公开生成夹具缺EOS/PAD绑定的失败及修正后的定向2/2、完整21/21结果均保存在validation报告。492份原来源字节保持；Python3.10 AST、两Bash入口、README命令和同步清单见delivery报告。\n'
    if '最终完整离线 CPU 验收 **21/21通过、0skip**' not in readme.read_text(encoding='utf-8'):
        with readme.open('a',encoding='utf-8',newline='\n') as stream:stream.write(note)
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_suffix_kv_eval.py',
             ROOT/'tests/validate_samsone356m_suffix_kv_eval.py',Path(__file__)]
    for path in pyfiles:ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    scripts=[PACKAGE/'run.sh',ROOT/'code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh']
    for script in scripts:subprocess.run([bash,'-n',str(script)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(PACKAGE/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    delivery=ROOT/'audit_reports/samsone356m_suffix_kv_eval_delivery.json'
    sync=set(parents)|{p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file()}
    sync.update(p.relative_to(ROOT).as_posix() for p in [*pyfiles,*scripts,validation,delivery,ROOT/'RM.md'])
    # Include actual new-route runtime assets and fixtures used by acceptance.
    for name in ('samsone356m_s2_l18_28x3_suffix_kv_lora','samsone356m_s2_l18_28x3_delta_reentry_sigmoid0'):
        sync.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'code/RSmol'/name).rglob('*')
                    if p.is_file() and p.suffix in ('.py','.json','.sh','.md','.txt'))
    sync.add((PACKAGE/'sync_files.txt').relative_to(ROOT).as_posix())
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n',encoding='utf-8',newline='\n')
    new_files=[*pyfiles,*scripts,PACKAGE/'README.md',PACKAGE/'sync_files.txt',PACKAGE/'parent_sources.json',PACKAGE/'rm_before.json']
    for path in new_files:
        if b'\r\n' in path.read_bytes() or any(x.rstrip()!=x for x in path.read_text(encoding='utf-8').splitlines()):
            raise ValueError('LF/whitespace error: '+str(path))
    checks=dict(status='PASS',python310_ast_files=len(pyfiles),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),
                preserved_sources=len(parents),old_rm_bytes_preserved=before['bytes'],sync_paths=len(sync))
    value=dict(status='CODE_READY_CPU_VALIDATED',checks=checks,acceptance={k:v for k,v in latest.items() if k!='source_sha256'},
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in new_files},
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',gpu_memory_throughput_scores='NOT_RUN',remote_submission='NOT_RUN'),
        constraints='Local Windows code -> GitHub -> remote Linux assets/execution. No automatic stage/commit/push/install/submission.')
    delivery.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    missing=[n for n in sync if not (ROOT/n).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sorted(sync))+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored paths: {missing}; {ignored.stdout}')
    subprocess.run(['git','diff','--check','--','RM.md',*[str(p.relative_to(ROOT)) for p in new_files]],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':main()
