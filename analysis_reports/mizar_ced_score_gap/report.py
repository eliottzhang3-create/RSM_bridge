"""Offline score-gap explanation, with original question-level examples."""
from collections import Counter
from html import escape as e
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mizar_ced_native_slots_report'))
from report import SVG,BLUE,ORANGE,GREEN,RED,PURPLE,GRAY,forest,table,legend

S=json.loads((HERE/'analysis.json').read_text(encoding='utf-8'))
ROWS=[json.loads(line) for line in (HERE/'joined_questions.jsonl').open(encoding='utf-8')]
STAGES=['diagnostic_correct','generated_label_correct','canonical_label_official_correct','strip_prefix_official_correct','official_correct']
LABELS=['有效选项argmax','自由生成标签','标签对应标准正文','实际正文去标签','完整输出官方评分']
COHORTS={'all':'全部2000题','mmau':'MMAU1000','mmar':'MMAR1000'}


def summary(cohort,target):return next(r for r in S['summary'] if r['cohort']==cohort and r['target']==target)
def differences(cohort,metric):return next(r for r in S['paired_model_differences'] if r['cohort']==cohort and r['metric']==metric)
def percent(n,d):return f'{100*n/d:.2f}%'


def trend(cohort):
    n=summary(cohort,'base')['n'];s=SVG(445,'选项诊断到官方评分的五步桥接')
    legend(s,70,26,[('非循环 Base',BLUE),('MeSH',ORANGE)])
    x,y,w,height=75,80,950,260
    lower,upper=(.3,.6)
    for tick in [.3,.35,.4,.45,.5,.55,.6]:
        yy=y+height*(upper-tick)/(upper-lower);s.line(x,yy,x+w,yy);s.text(x-10,yy+5,f'{tick*100:.0f}',12,anchor='end')
    for target,color in [('base',BLUE),('mesh',ORANGE)]:
        r=summary(cohort,target);points=[]
        for i,k in enumerate(STAGES):
            xx=x+i*w/4;yy=y+height*(upper-r[k]/n)/(upper-lower);points.append((xx,yy))
            offset=-15 if target=='base' else 25
            s.dot(xx,yy,color,5);s.text(xx,yy+offset,percent(r[k],n),14,anchor='middle',color=color,weight=600)
        s.path(points,color,2.5)
    for i,label in enumerate(LABELS):s.text(x+i*w/4,y+height+35,label,12,anchor='middle')
    s.text(70,418,'五步为可复核的输出/评分桥接，不是五次模型推理，也不是唯一的机制因果归因。',13)
    return s.done()


def scores(cohort):
    s=SVG(295,'MeSH相对非循环Base的配对准确率差')
    labels=[('diagnostic_correct','选项内诊断',BLUE),('generated_label_correct','自由生成标签',PURPLE),('official_correct','官方完整输出',ORANGE)]
    rows=[(label,differences(cohort,key),color) for key,label,color in labels]
    forest(s,230,75,520,rows,-.07,.07,'MeSH − 非循环 Base（pp）；配对bootstrap95%CI',ticks=[-.06,-.04,-.02,0,.02,.04,.06])
    s.text(65,256,'三种口径都不能据此宣称某架构显著更优：独立训练checkpoint，且总体差异区间跨0。',13)
    return s.done()


def invalid():
    s=SVG(360,'MMAR二选题是官方差距的主要来源')
    stages=['diagnostic_correct','generated_label_correct','official_correct'];names=['有效a/b argmax','生成标签正确','官方正文评分']
    sel=[r for r in S['breakdown'] if r['benchmark']=='mmar' and r['type']=='option_count' and r['label']=='2']
    legend(s,70,28,[('非循环 Base',BLUE),('MeSH',ORANGE)])
    x,y,w,hh=75,90,900,190
    for tick in [0,20,40,60,80,100]:
        yy=y+hh*(1-tick/100);s.line(x,yy,x+w,yy);s.text(x-10,yy+4,str(tick),12,anchor='end')
    for i,metric in enumerate(stages):
        for j,(target,color) in enumerate([('base',BLUE),('mesh',ORANGE)]):
            row=next(r for r in sel if r['target']==target);v=100*row[metric]/171
            xx=x+(i+.5)*w/3+(j-1)*55;yy=y+hh*(1-v/100)
            s.rect(xx+2,yy,50,hh*v/100,color);s.text(xx+27,yy-10,f"{row[metric]}/171",14,anchor='middle',color=color)
        s.text(x+(i+.5)*w/3,hh+y+28,names[i],13,anchor='middle')
    s.text(70,343,'二选题官方Base96、MeSH76，相差20题；整个MMAR官方差19题，其他题型合计反而MeSH多1题。',13)
    return s.done()


def netloss():
    s=SVG(375,'诊断正确与官方正确之间的双向转换')
    entries=[('base','诊断对→官方错',55,RED),('base','诊断错→官方对',39,GREEN),
             ('mesh','诊断对→官方错',71,RED),('mesh','诊断错→官方对',23,GREEN)]
    for i,(target,label,n,color) in enumerate(entries):
        y=70+i*65;s.text(55,y+18,('Base' if target=='base' else 'MeSH')+' · '+label,14)
        s.rect(310,y,8*n,30,color);s.text(325+8*n,y+21,str(n)+'题',15,color=color)
    s.text(55,355,'Base：938 −55 +39 =922；MeSH：944 −71 +23 =896。两种口径不是单向“扣分关系”。',14)
    return s.done()


def examples():
    data=[]
    def ex(title,key,target,explain):
        r=next(r for r in ROWS if r['key']==key and r['target']==target)
        data.append((title,r,explain))
    ex('1 · 二选题却输出d)，正文决定官方对错','mmar:nAQGyJjR8X8_00-00-00_00-00-15','mesh',
       '选项a=No、b=Yes，GT=No。MeSH在a/b中选a，诊断判对；但完整词表选d，随后生成yes，官方判错。Base同题在a/b中选b（诊断错），却生成d) no，官方判对。这是“受限标签”和“自由生成正文”真正分离的例子。')
    ex('2 · 正确字母和正文仍可能被标签a污染','mmau:fec8ab27-1ce8-4a4f-90b1-634ec6c30d88','mesh',
       'GT正文Woman and child不含a，错误选项A man and a child含a。完整输出的a)被tokenize为单词a，命中错误选项独有词，于是官方判错；只去掉标签正文不变即可判对。Base同题也中招。')
    ex('3 · 标签正确，继续解释引入干扰词','mmau:62b58932-80b8-4c3b-8229-cf356ad7d059','mesh',
       '模型以正确c)和正确选项正文开头，但追加解释引入错误选项中的a、the等词，违反“不得含错误选项独有词”的官方规则。官方评价完整生成，不只看标签或第一句。')
    ex('4 · 官方词集合会忽略顺序，错误选项也可能得分','mmau:bbabe360-0573-43d4-b2e6-6892150cbdcd','base',
       '这些选项的事件顺序不同，但包含同一组单词。官方用set比较会丢弃词序与重复次数，因此错误顺序的正文也能满足其条件。此例不是新增正确答案，而是评分语义区别。')
    return ''.join('<article><h3>'+e(title)+'</h3><p class="small">'+e(r['key'])+'</p>'+table(['字段','内容'],[
        ['题目',r['question']],['选项',' | '.join(f'{chr(97+i)}) {ch}' for i,ch in enumerate(r['choices']))],
        ['GT',r['answer']],['诊断选择',chr(97+r['diag_choice'])+') '+r['diag_choice_text']],
        ['原始生成',r['generated_text']],['结果',f"诊断{'对' if r['diagnostic_correct'] else '错'}；官方{'对' if r['official_correct'] else '错'}"]])+
        '<p>'+e(explain)+'</p></article>' for title,r,explain in data)


def main():
    pieces=[]
    for cohort,title in COHORTS.items():
        b,m=summary(cohort,'base'),summary(cohort,'mesh')
        pieces.append('<section><h2>'+e(title)+'：先对齐真正的非循环Base</h2>'+table(
            ['指标','非循环Base','MeSH','MeSH−Base'],[
                [lab,percent(b[k],b['n']),percent(m[k],m['n']),f"{100*(m[k]-b[k])/b['n']:+.2f} pp"]
                for k,lab in [('diagnostic_correct','有效选项字母argmax'),('generated_label_correct','自由生成开头标签'),('official_correct','官方完整生成评分')]])+
            '<div class="chart">'+trend(cohort)+'</div><div class="chart">'+scores(cohort)+'</div></section>')
    decrows=[]
    for i,label in enumerate(['A 允许完整词表生成首token','B 将标签映射的标准正文交给官方词集合','C 换成模型实际生成正文（去标签）','D 恢复标签前缀，得到正式官方分']):
        a=[r for r in S['decomposition'] if r['cohort']=='all' and r['stage'].startswith(chr(65+i))]
        b,m=[next(r for r in a if r['target']==t) for t in ('base','mesh')]
        decrows.append([label,f"{b['after_correct']-b['before_correct']:+d}",f"{m['after_correct']-m['before_correct']:+d}",
                        f"{m['after_correct']-m['before_correct']-b['after_correct']+b['before_correct']:+d}"])
    maintext='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mizar · 官方评分与选项诊断分数差异</title><style>
    *{box-sizing:border-box}body{font-family:"Microsoft YaHei",Arial,sans-serif;color:#23364c;background:#f0f4f8;margin:0;line-height:1.85}main{max-width:1190px;margin:auto;padding:35px 25px 70px}h1{font-size:34px;line-height:1.5}h2{font-size:25px;line-height:1.5}h3{font-size:19px}section{background:white;padding:28px;border-radius:9px;margin:24px 0}.lead{font-size:19px}.note{background:#fff1df;padding:15px 19px;border-radius:6px}.chart{overflow:auto;margin:20px 0}.chart svg{display:block;width:100%;height:auto;min-width:760px}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:11px;text-align:left;border-bottom:1px solid #e0e7ef;vertical-align:top;overflow-wrap:anywhere}th{background:#edf3fa}article{border-top:1px solid #dfe7ef;padding:15px 0}.small{font-size:12px;color:#58708a}a{color:#255db1}code{background:#eaf0f7;padding:2px 5px}li{margin:10px 0}.eyebrow{letter-spacing:1.5px;font-size:12px;color:#54708e} @media(max-width:700px){main{padding:20px 10px}section{padding:17px}h1{font-size:27px}}@media print{body{background:#fff}section{padding:10px 0}.chart svg{min-width:0}}
    </style></head><body><main><div class="eyebrow">MIZAR S1 CED · STEP17313 · SAVED-GENERATION SCORE AUDIT</div><h1>MeSH是否超越Base？<br>选项内判对，为什么官方生成评分会下降</h1>
    <p class="lead"><b>不能说MeSH已经超越非循环Baseline。</b>之前五槽报告主要比较MeSH与普通循环Recursive；真正非循环Base在当前选项诊断上46.9%，MeSH47.2%，只差0.3pp且区间跨0。官方生成则为46.1%与44.8%，Base高1.3pp，同样区间跨0。</p>
    <p class="note">本分析逐题连接两模型官方生成、原完整出口诊断与原官方scorer。4,000题首生成token全部等于诊断记录中的完整词表argmax；checkpoint/runtime/scorer SHA及题面选项均对齐。没有重跑推理、没有更改官方评分。删除标签等仅为离线敏感性分析。</p>'''+''.join(pieces)+'''
    <section><h2>1. 先区分三种模型与三种分数</h2><p>非循环Base是原30独立层模型；Recursive是20物理层、5+10×2+5普通循环；MeSH是在两遍循环上加入五槽记忆。上份内部报告的45.1%对应Recursive，不是非循环Base的46.9%。</p>
    <p>选项诊断只比较有效裸小写字母；生成标签是greedy完整词表选择的实际开头；官方评分对完整生成正文做词集合匹配。前者可以禁止模型选择不存在的选项，后两者不做这一限制。</p></section>
    <section><h2>2. 精确桥接：差异不是权重或首token推理不一致</h2>
    <p>两个模型在两项benchmark的checkpoint SHA和runtime SHA均与对应诊断一致；题目原记录/选项/GT和小写prompt逐题一致；scorer本地源码SHA与远程run_config一致，抽取原string_match函数重评，精确复现519/403/512/384四个官方正确数。旧官方跑4090、诊断跑3090，但4,000题首token与诊断完整词表argmax全部一致，因此此次首选择口径差可直接核对，不必假设设备引发翻转。旧生成记录没保存波形或prefix SHA，不能宣称逐值输入完全同一。</p>
    <p>下面的桥接把两个可观察终点连接起来，净增减可精确相加。B/C步骤的顺序固定，不能解释为唯一机制因果贡献。</p>'''+table(['桥接步骤','Base题数变化','MeSH题数变化','相对Base多/少几题'],decrows)+'''
    <p><b>Base：</b>938 →923 →941 →952 →922；<b>MeSH：</b>944 →891 →907 →922 →896。初始MeSH多6题，经完整生成首标签这一关后变为少32题；后续正文与评分规则合计回补6题，最终少26题。</p>
    <p>这不是说所有非法标签都会被官方判错。恰恰相反，官方主要看正文；例如二选题生成<code>d) no</code>仍可以判对。因此需要同时看受限选择、生成标签和正文，不能只把“非法标签数”当作损失题数。</p></section>
    <section><h2>3. 主要分歧集中在MMAR二选题</h2><div class="chart">'''+invalid()+'''</div>
    <p>MMAR171道二选题，Base受限选择84题正确、MeSH83题，几乎一样；官方评分Base96题、MeSH76题。两者官方差20题，而MMAR全部1000题只差19题，差异几乎集中在二选题。四选MMAR中Base302/815、MeSH304/815。</p>
    <p>MeSH的171道二选题有72题首token不在有效a/b中，大量生成d)；Base有40题。MeSH在MMAU另有8道二选题也生成d)。在全部2000题中，MeSH共82题首token不属于有效候选字母，Base44题；其中原本受限诊断正确的分别为53题和15题。这是“受限argmax看起来更好，却不等于原生输出”的直接证据。</p>
    <p>但原生正文有时会纠正标签，有时会偏向另一答案；不能仅凭本次记录把这种d)偏好归因于训练数据、记忆槽或某个router，需要额外实验。</p></section>
    <section><h2>4. 官方scorer既可能扣分，也可能额外给分</h2><p>官方函数先用<code>set(re.findall(r'\\b\\w+\\b', text.lower()))</code>得到词集合，再要求：①包含所有GT词；②不含错误选项独有词。它不直接解析a/b/c/d，也不保留词序和重复次数。</p>
    <ul><li><b>标签污染：</b>例如正确正文不含a，而错误选项含冠词a，正确输出a)也可能被判错。只去掉开头标签，Base从922升到952（+30题），MeSH从896升到922（+26题）。此效应反而多扣Base4题，因此不是MeSH落后的主因。</li>
    <li><b>追加解释/改写：</b>正确标签后继续生成，会缺GT词、换词形或带入错误选项词。相对“实际标签对应的标准选项正文”，换为模型实际去标签正文，Base损20题、救回31题；MeSH损34题、救回49题，净变化分别+11/+15。不能把这一净数称为纯输出质量改善。</li>
    <li><b>词集合宽松：</b>事件顺序、角色对应关系不同但词相同，官方可能把错误选项判对；重复正文对应不同槽也与单一槽GT政策不同。对标准选项正文重评分，可额外接受Base18、MeSH16个原标签GT判错的样本。</li></ul>
    <p>这些敏感性分数只用来解释差异，不替代官方分数，也不证明某一种评分能完整代表音频理解。</p><div class="chart">'''+netloss()+'''</div></section>
    <section><h2>5. 真实样本：逐条看差异是怎样发生的</h2>'''+examples()+'''</section>
    <section><h2>结论与建议</h2><ol><li><b>目前没有“MeSH已经超过非循环Base”的充分证据。</b>选项诊断47.2%对46.9%仅差0.3pp，配对95%CI[−2.05,+2.75]；官方44.8%对46.1%差−1.3pp，CI[−3.60,+1.15]。两者都跨0，且checkpoint独立训练，不能单独归因架构。</li>
    <li><b>循环内部收益仍成立，但不等于端到端优势。</b>MeSH第二遍比自身提前出口有较大净增，与非循环完整模型谁更好是另一个问题。当前受限选项选择掩盖了原生生成中存在的非法标签/正文分歧。</li>
    <li><b>保留两条指标线。</b>机制分析继续用受限字母accuracy、NLL_choice、NLL_vocab与有效候选letter_mass；端到端性能继续报告原始生成+官方scorer，同时单列合法标签率、正文/标签一致性以及二选/四选分组。不要将受限字母诊断称为官方score。</li>
    <li><b>下一步优先诊断二选题的标签先验。</b>在现有数据上观察完整词表d与a/b的相对logits、合法字母总质量及原生正文选择。若之后做受限解码或规范化评分，必须作为新协议独立报告，不能覆盖旧官方结果。</li></ol></section>
    <section><h2>复核范围与文件</h2><p>四组官方eval报告均PASS、各1000生成、0跳过；五道MMAR GT未唯一映射样本在两模型官方也都未得分，因此不是本次分数反转的来源。原始完整词表logits未保存；本次依据保存的完整词表argmax ID与首生成ID精确相等，不重建未保存概率。</p>
    <p>全部统计为同题配对，bootstrap5000次seed1234，percentile95%区间为逐项未多重校正。正文反事实只运行原评分函数，不是新的模型生成。旧官方/诊断之间首token一致不能证明其后所有hidden逐值一致。</p>
    <p><a href="analysis.json">完整审计与统计</a> · <a href="summary.csv">分数表</a> · <a href="decomposition.csv">逐步桥接</a> · <a href="paired_differences.csv">配对区间</a> · <a href="breakdown.csv">选项数/任务分组</a> · <a href="joined_questions.jsonl">4000条逐题连接结果</a></p>
    <p class="small">源目录：C:/Xlance/assets/InnerAnalysis/MizarAnaysis/base、mesh，以及同目录mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1。原输入与模型代码只读；未新训练/推理。</p></section></main></body></html>'''
    maintext='\n'.join(line.rstrip() for line in maintext.replace('</section>','</section>\n').splitlines())+'\n'
    path=HERE/'mizar-official-vs-choice-score.html';path.write_text(maintext,encoding='utf-8',newline='\n')
    print(path)


if __name__=='__main__':main()
