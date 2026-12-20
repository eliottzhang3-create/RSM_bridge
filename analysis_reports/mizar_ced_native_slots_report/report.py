"""Build an offline HTML report with standalone scientific SVG figures."""
from html import escape as esc
import json
import math
from pathlib import Path
import numpy as np
from extract import METRICS, REGIONS
from statistics import interval, PATHS, NAMES, write_csv

HERE=Path(__file__).resolve().parent
S=json.loads((HERE/'statistics.json').read_text(encoding='utf-8'))
A=json.loads((HERE/'audit.json').read_text(encoding='utf-8'))
META=json.loads((HERE/'metadata.json').read_text(encoding='utf-8'))
D={t:dict(np.load(HERE/(t+'_compact.npz'))) for t in NAMES}
BLUE='#2563eb';ORANGE='#d47720';GREEN='#16816b';RED='#c34854';PURPLE='#8a5db5';GRAY='#62738b'
COLORS=[GRAY,BLUE,GREEN,ORANGE,PURPLE]
SOURCE_COLORS=[GRAY,BLUE,PURPLE,GREEN]
CN={'audio':'Audio','sep':'SEP','question':'Question','options':'Options','eos':'EOS','padding':'Padding','decision':'Decision'}
PH=['Prefix','Loop 1','Loop 2'];COHORTS={'all':'全部 2,000 题','mmau':'MMAU 1,000 题','mmar':'MMAR 1,000 题'}
CONDS={'clean':'Clean · 正确音频','silence':'Silence · 零波形'}
EXIT_LABELS=['Recursive T1','Recursive T2','MeSH direct','MeSH bridge','MeSH T2']


def f(value,d=2):return f'{value:.{d}f}'
def pct(value,d=2):return f(value*100,d)+'%'
def pp(value,d=2):return f'{value*100:+.{d}f} pp'
def ci(row):return f"{pp(row['mean'])}，95% CI [{row['lo']*100:.2f}, {row['hi']*100:.2f}]"
def find(key,**kw):return next(r for r in S[key] if all(r.get(k)==v for k,v in kw.items()))
def mask(cohort):return np.ones(2000,dtype=bool) if cohort=='all' else np.asarray([r['benchmark']==cohort for r in META])
def G(key,cohort):return np.asarray(S['geometry'][key][cohort],float)
def L(cohort):return np.asarray(S['lens'][cohort],float)
def h(text):return esc(str(text))


class SVG:
    def __init__(self,height,title,width=1120):
        self.w,self.height=width,height
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{h(title)}" viewBox="0 0 {width} {height}" width="{width}" height="{height}"><title>{h(title)}</title>',
        '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;fill:#24364b;font-size:14px} .tick{font-size:12px;fill:#5b6d82}.panel{font-size:17px;font-weight:600}</style>',
        f'<rect width="{width}" height="{height}" fill="#fff"/>']
    def text(self,x,y,text,size=14,anchor='start',color=None,weight=None):
        style=f'font-size:{size}px;'+(f'fill:{color};' if color else '')+(f'font-weight:{weight};' if weight else '')
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" style="{style}">{h(text)}</text>')
    def line(self,x,y,x2,y2,color='#dce3ed',width=1,dash=False):
        self.parts.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"'+(' stroke-dasharray="5 4"' if dash else '')+'/>')
    def rect(self,x,y,w,height,color,tip=None):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{max(0,w)}" height="{max(0,height)}" fill="{color}">'+(f'<title>{h(tip)}</title>' if tip else '')+'</rect>')
    def dot(self,x,y,color,r=4,tip=None):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}">'+(f'<title>{h(tip)}</title>' if tip else '')+'</circle>')
    def path(self,points,color,width=2):
        self.parts.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+f'" stroke="{color}" stroke-width="{width}" fill="none"/>')
    def done(self):return ''.join(self.parts)+'</svg>'


def seq(v,lo=0,hi=1):
    t=float(np.clip((v-lo)/(hi-lo),0,1));a=np.array([241,246,254]);b=np.array([24,67,139])
    return '#'+''.join(f'{int(z):02x}' for z in a+(b-a)*t)


def divcolor(v,limit=.4):
    t=float(np.clip(abs(v)/limit,0,1));a=np.array([248,249,251]);b=np.array([30,108,175] if v<0 else [199,92,40])
    return '#'+''.join(f'{int(z):02x}' for z in a+(b-a)*t)


def heat(s,x,y,values,rows,cols,title,cellw=65,cellh=38,fmt=lambda v:f'{v*100:.1f}',lo=0,hi=1,div=False):
    a=np.asarray(values,float);s.text(x,y-35,title,16,weight=600)
    for j,label in enumerate(cols):s.text(x+(j+.5)*cellw,y-12,label,12,anchor='middle')
    for i,label in enumerate(rows):
        s.text(x-12,y+(i+.63)*cellh,label,12,anchor='end')
        for j,v in enumerate(a[i]):
            if not np.isfinite(v):color,labelv='#f0f0f0','NA'
            else:color,labelv=(divcolor(v,max(abs(lo),abs(hi))) if div else seq(v,lo,hi)),fmt(v)
            s.rect(x+j*cellw+1,y+i*cellh+1,cellw-2,cellh-2,color,f'{label} / {cols[j]}: {v:.9g}')
            dark=(abs(v)/max(abs(lo),abs(hi))>.55) if div else ((v-lo)/(hi-lo)>.55)
            s.text(x+(j+.5)*cellw,y+(i+.64)*cellh,labelv,12,anchor='middle',color='#fff' if dark else '#21344e')


def legend(s,x,y,items):
    for label,color in items:
        s.rect(x,y-11,13,13,color);s.text(x+21,y,label,13);x+=max(130,len(label)*10+38)


def grouped(s,x,y,w,height,labels,series,maximum=1,unit=100,baseline=0,title='',colors=None):
    colors=colors or [BLUE,ORANGE];s.text(x,y-37,title,16,weight=600)
    for t in np.linspace(0,maximum,6):
        yy=y+height*(1-t/maximum);s.line(x,yy,x+w,yy)
        s.text(x-10,yy+4,f(t*unit,0),12,anchor='end')
    for i,label in enumerate(labels):
        center=x+(i+.5)*w/len(labels);bw=min(42,w/len(labels)/(len(series)+1))
        for j,(name,values) in enumerate(series):
            v=values[i];xx=center+(j-len(series)/2)*bw;yy=y+height*(1-v/maximum)
            s.rect(xx+2,yy,bw-4,y+height-yy,colors[j],f'{label} · {name}: {v*unit:.5f}')
            s.text(xx+bw/2,yy-7,f(v*unit,1),12,anchor='middle',color=colors[j])
        s.text(center,y+height+25,label,12,anchor='middle')


def forest(s,x,y,w,rows,lo,hi,title,ticks=None):
    s.text(x,y-35,title,16,weight=600)
    scale=lambda v:x+w*(v-lo)/(hi-lo)
    rh=39;bottom=y+rh*len(rows)
    for t in ticks if ticks is not None else np.linspace(lo,hi,6):
        xx=scale(t);s.line(xx,y-13,xx,bottom+2,'#dfe5ee',1,dash=t!=0)
        s.text(xx,bottom+26,f(t*100,0),12,anchor='middle')
    for i,(label,r,color) in enumerate(rows):
        yy=y+(i+.45)*rh
        s.text(x-12,yy+5,label,12,anchor='end')
        s.line(scale(r['lo']),yy,scale(r['hi']),yy,color,2)
        s.line(scale(r['lo']),yy-5,scale(r['lo']),yy+5,color,2)
        s.line(scale(r['hi']),yy-5,scale(r['hi']),yy+5,color,2)
        s.dot(scale(r['mean']),yy,color)
        s.text(x+w+14,yy+5,f"{r['mean']*100:+.2f} [{r['lo']*100:.2f}, {r['hi']*100:.2f}]",12,color=color)


def fig1(cohort,condition):
    s=SVG(390,'各出口 Clean 与 Silence 正确率')
    rows=[('recursive',0),('recursive',1),('mesh',0),('mesh',1),('mesh',2)]
    values=[[(find('behavior',cohort=cohort,target=t,condition=c,exit=NAMES[t][e])['correct']['mean']) for t,e in rows] for c in ('clean','silence')]
    legend(s,85,27,[(CONDS['clean'],BLUE),(CONDS['silence'],ORANGE)])
    grouped(s,85,85,950,235,EXIT_LABELS,list(zip(['Clean','Silence'],values)),maximum=.65,title='Accuracy（%）；完整原题分母')
    return s.done()


def fig2(cohort,condition):
    s=SVG(505,'第二遍增益及音频依赖交互的配对置信区间')
    rows=[]
    for _t,_a,_b,label in PATHS:
        for c,color in [('clean',BLUE),('silence',ORANGE)]:
            rows.append((label.replace('普通循环','Recursive')+' · '+c,find('gains',cohort=cohort,path=label,condition=c),color))
        rows.append(('↳ Clean增益 − Silence增益',find('interactions',cohort=cohort,path=label),GREEN))
    forest(s,330,70,470,rows,-.06,.27,'Accuracy 差（pp）；圆点均值 / 线段配对 95% CI',ticks=[-.05,0,.05,.1,.15,.2,.25])
    return s.done()


def fig3(cohort,condition):
    s=SVG(390,'第二遍纠错与退化题数')
    rows=[r for r in S['transitions'] if r['cohort']==cohort]
    maxv=max(max(r['corrected'],r['degraded']) for r in rows)*1.16
    x0=610;scale=390/maxv
    s.text(55,29,'逐题状态变化；绿色为错→对，红色为对→错；两者差为净增',16,weight=600)
    s.line(x0,48,x0,340,GRAY)
    for i,r in enumerate(rows):
        y=61+i*46;s.text(40,y+18,r['path'].replace('普通循环','Recursive')+' · '+r['condition'],13)
        a,b=r['corrected'],r['degraded']
        s.rect(x0-b*scale,y,b*scale,27,RED,f'对→错 {b}');s.rect(x0+2,y,a*scale,27,GREEN,f'错→对 {a}')
        s.text(x0-b*scale-8,y+19,str(b),13,anchor='end',color=RED)
        s.text(x0+a*scale+10,y+19,str(a),13,color=GREEN)
    return s.done()


def fig4(cohort,condition):
    s=SVG(590,'候选字母概率质量与负对数概率分解')
    paths=[('recursive',0),('recursive',1),('mesh',0),('mesh',1),('mesh',2)]
    values=[[find('behavior',cohort=cohort,target=t,condition=c,exit=NAMES[t][e])['letter_mass']['mean'] for t,e in paths] for c in ('clean','silence')]
    legend(s,80,24,[('Clean',BLUE),('Silence',ORANGE)])
    grouped(s,80,80,945,170,EXIT_LABELS,list(zip(['Clean','Silence'],values)),maximum=1,title='完整词表中的候选总质量 letter_mass（%）')
    rows=[r for r in S['probability_changes'] if r['cohort']==cohort and r['condition']==condition]
    left,right=410,900;lo,hi=-1.7,.7;sc=lambda v:left+(right-left)*(v-lo)/(hi-lo)
    s.text(50,328,f'{CONDS[condition]}：ΔNLL_vocab = ΔNLL_choice + Δ[−ln(letter_mass)]',16,weight=600)
    legend(s,52,356,[('ΔNLL_choice',PURPLE),('Δ质量惩罚',ORANGE),('ΔNLL_vocab',GREEN)])
    for t in [-1.5,-1,-.5,0,.5]:
        s.line(sc(t),378,sc(t),532,'#dae2ec');s.text(sc(t),553,f(t,1),12,anchor='middle')
    for i,r in enumerate(rows):
        y=394+i*49;s.text(45,y+5,r['path'].replace('普通循环','Recursive'),13)
        for j,(metric,color) in enumerate([('nll_choice',PURPLE),('mass_penalty',ORANGE),('nll_vocab',GREEN)]):
            v=r[metric]['mean'];yy=y+(j-1)*11
            s.line(sc(0),yy,sc(v),yy,color,5);s.dot(sc(v),yy,color,3)
        s.text(932,y+5,f"总变化 {r['nll_vocab']['mean']:+.3f}",12,color=GREEN)
    return s.done()


def fig5(cohort,condition):
    s=SVG(795,'三个阶段的五槽写入和读取路由')
    a=G('route',cohort)[['clean','silence'].index(condition)]
    selected=[0,2,3,1,4,5,8];labels=[CN[REGIONS[r]] for r in selected]
    s.text(35,25,'每题先在区域内平均，再按题等权；每行五槽概率之和 = 100%',15)
    for p in range(3):
        for d in range(2):
            x=105+d*550;y=87+p*235
            heat(s,x,y,a[p,d,selected],labels,[f'm{j}' for j in range(5)],PH[p]+' · '+['Write','Read'][d],cellw=78,cellh=25,fmt=lambda v:f(v*100,1))
    return s.done()


def fig6(cohort,condition):
    s=SVG(610,'路由的循环变化和音频敏感性')
    c=['clean','silence'].index(condition);a=G('route',cohort)[c];r=[0,3,8]
    for d in range(2):
        heat(s,115+d*550,90,(a[2,d]-a[1,d])[r],['Audio','Options','Decision'],[f'm{i}' for i in range(5)],
            f'Loop2 − Loop1 · {['Write','Read'][d]}（pp）',cellw=75,cellh=45,fmt=lambda v:f'{v*100:+.1f}',lo=-1,hi=1,div=True)
    js=G('clean_silence_route_jsd',cohort)
    heat(s,185,360,js[:,:,r].reshape(6,3),[p+'/'+d for p in PH for d in ('W','R')],['Audio','Options','Decision'],
        'Clean/Silence 路由 JSD（nats；越大表示分布变化越大）',cellw=205,cellh=30,fmt=lambda v:f(v,5),lo=0,hi=.03)
    return s.done()


def fig7(cohort,condition):
    s=SVG(420,'最终Decision读取权重与实际槽贡献')
    c=['clean','silence'].index(condition)
    route=G('route',cohort)[c,2,1,8];proj=G('slot_proj',cohort)[c,2,8];rms=G('memory_rms',cohort)[c,3,8]
    grouped(s,82,86,920,210,[f'm{i}' for i in range(5)],[('读取概率',route),('实际投影份额',proj)],maximum=1,
        title='最终 Decision：read_router2 概率 vs. r_b M_b 沿总 read 方向的带符号投影',colors=[BLUE,GREEN])
    legend(s,85,28,[('读取概率 r_b',BLUE),('实际投影份额',GREEN)])
    for j,v in enumerate(rms):s.text(82+(j+.5)*920/5,355,'槽 RMS '+f(v,3),12,anchor='middle')
    s.text(85,391,'投影份额允许负数；此处各分量平均几乎非负。不是因果贡献率或被使用信息量。',13)
    return s.done()


def fig8(cohort,condition):
    s=SVG(645,'读出向量的四种来源分解')
    c=['clean','silence'].index(condition)
    for i,r in enumerate([0,3,8]):
        for j,(key,title) in enumerate([('source_coef','有效来源系数（不要求和为1）'),('source_proj','带符号投影份额（约和为1）')]):
            values=G(key,cohort)[c,:,r]
            heat(s,145+j*545,91+i*185,values,PH,['E','P','C1','C2'],CN[REGIONS[r]]+' · '+title,
                cellw=80,cellh=35,fmt=lambda v:f(v,4) if abs(v)<.001 else f(v,3),lo=0,hi=1)
    return s.done()


def fig9(cohort,condition):
    s=SVG(370,'槽位几何相似度的阶段变化')
    c=['clean','silence'].index(condition)
    a=G('slot_cos',cohort)[c]
    for j,stage in enumerate([1,2,3]):
        heat(s,75+j*365,95,a[stage,8],[f'm{i}' for i in range(5)],[f'm{i}' for i in range(5)],
            PH[j]+' 后 · Decision 余弦',cellw=54,cellh=38,fmt=lambda v:f(v,3),lo=.7,hi=1)
    s.text(50,340,'颜色范围固定为 0.7–1.0；展示同位置余弦，不能据此判断某槽的语义标签或因果必要性。',13)
    return s.done()


def fig10(cohort,condition):
    s=SVG(435,'各槽和原生read的直接logit lens')
    c=['clean','silence'].index(condition);a=L(cohort)[c]
    heat(s,100,90,a[:,:,0],PH,['m0','m1','m2','m3','m4','read'],
        '原 FinalNorm+head 的候选正确率（%；没有 coda）',cellw=74,cellh=45,fmt=lambda v:f(v*100,2),lo=0,hi=.6)
    heat(s,100,295,a[:,:,7]/math.log(10),PH,['m0','m1','m2','m3','m4','read'],
        '候选字母质量的平均 log10（等价于几何平均质量的 log10）',cellw=74,cellh=36,fmt=lambda v:f(v,2),lo=-12,hi=0)
    # Use a direct factual annotation rather than a spurious chance baseline.
    s.text(635,110,'完整 MeSH T2（经过 coda）',17,weight=600)
    score=find('behavior',cohort=cohort,target='mesh',condition=condition,exit='mesh_t2')
    s.text(635,156,pct(score['correct']['mean']),32,color=BLUE,weight=600)
    s.text(635,192,'letter_mass 均值 '+pct(score['letter_mass']['mean']),16)
    s.text(635,250,'单槽可读性 ≠ 原生实际贡献',16,color=RED,weight=600)
    s.text(635,285,'m1/m3/m4 有相近可读性，实际读取份额很小。',13)
    s.text(635,321,'原始 read 的字母质量很低；coda 显著改变输出。',13)
    return s.done()


def fig11(cohort,condition):
    s=SVG(475,'两遍对应中间层输出的几何变化')
    c=['clean','silence'].index(condition)
    legend(s,75,28,[('Audio',BLUE),('Options',ORANGE),('Decision',GREEN)])
    for j,t in enumerate(['recursive','mesh']):
        x=70+j*550;y=100;w=440;hh=260
        s.text(x,y-35,t+' · 两遍对应层输出余弦',17,weight=600)
        a=np.asarray(S['layers'][t][cohort]['loop_cos'])[c]
        for tick in [0,.2,.4,.6,.8,1]:
            yy=y+hh*(1-tick);s.line(x,yy,x+w,yy);s.text(x-10,yy+4,f(tick,1),12,anchor='end')
        for r,color in [(0,BLUE),(3,ORANGE),(8,GREEN)]:
            points=[(x+i*w/9,y+hh*(1-v)) for i,v in enumerate(a[r])];s.path(points,color,2.8)
            for xx,yy in points:s.dot(xx,yy,color,3)
        for i in range(10):s.text(x+i*w/9,y+hh+24,str(i+6),12,anchor='middle')
    s.text(60,423,'横轴为共享物理层的人类编号 6–15；余弦偏离1表示状态发生变化，不直接表示变好。',14)
    s.text(60,453,'跨模型为独立训练权重，几何差异含训练差异；本图不能证明MeSH的变化更“有效”。',13)
    return s.done()


def fig12(cohort,condition):
    s=SVG(385,'第二遍输出占比与纠错结果的关系')
    c=['clean','silence'].index(condition);a=D['mesh'];sel=mask(cohort)
    x=a['behavior'][:,c,1,0];y=a['behavior'][:,c,2,0]
    rows=[]
    for label,q in [('错→对',(x==0)&(y==1)),('对→错',(x==1)&(y==0)),('都对',(x==1)&(y==1)),('都错',(x==0)&(y==0))]:
        chosen=sel&q;r=interval(a['source_proj'][chosen,c,2,8,3]);rows.append((label+f' · n={chosen.sum()}',r,BLUE))
    forest(s,250,80,520,rows,.74,.85,'最终 Decision 的 C2 投影份额（%），按 bridge→T2 的事后结果分组',ticks=[.74,.76,.78,.8,.82,.84])
    s.text(65,325,'这是描述性事后分组；不是可在推理前使用的预测模型，也不能证明C2占比导致正确。',14)
    s.text(65,358,'四组都主要沿C2方向读出：第二遍占主导并不等于每一道题都被正确修正。',14)
    return s.done()


def fig13(cohort,condition):
    s=SVG(490,'跨模型收益和音频依赖交互')
    rows=[]
    for e,label in [('mesh_t1_direct','direct'),('mesh_t1_bridge','bridge')]:
        for c,color in [('clean',BLUE),('silence',ORANGE)]:
            rows.append((label+' · MeSH增益 − Recursive增益 · '+c,
                find('cross_model',cohort=cohort,kind='mesh_gain_minus_recursive_gain',mesh_early=e,condition=c),color))
        rows.append((label+' · 上述差值的 Clean − Silence',
            find('cross_model',cohort=cohort,kind='audio_gain_interaction_mesh_minus_recursive',mesh_early=e,condition='clean_minus_silence'),GREEN))
    rows.append(('完整出口 · MeSH − Recursive · Clean',find('cross_model',cohort=cohort,kind='full_accuracy_mesh_minus_recursive',condition='clean'),PURPLE))
    forest(s,425,80,355,rows,-.08,.25,'Accuracy 差（pp）；全部为同题配对区间',ticks=[-.05,0,.05,.1,.15,.2,.25])
    s.text(50,436,'独立训练checkpoint：该图描述这两个模型，不单独识别架构因果效应。bridge起点较弱，增益更大。',14)
    return s.done()


FIGS=[fig1,fig2,fig3,fig4,fig5,fig6,fig7,fig8,fig9,fig10,fig11,fig12,fig13]
TITLES=['完整出口与提前出口：准确率在哪里变化','音频依赖：把第二遍收益拆开看','“refine”是否单调：纠错和退化同时存在',
        '概率质量：正确率、候选NLL与字母质量不是同一件事','RQ1：阶段分工强于“五个模态专家”的直觉',
        '路由的两种变化：循环阶段变化与Clean/Silence变化','路由概率与实际贡献：slot4的权重为何会误导',
        '四来源分解：第二遍输出C2在最终读出中占主导','RQ3：五槽有差异，但不是五个独立语义方向',
        '答案可读性：slot2在第二遍变化，coda仍然关键','两遍内部状态：变化不等于改善',
        '成功与失败都由C2主导：占比不是成功证据','跨模型结论：较大的循环增益不等于更高的最终准确率']


def interpretation(i,cohort,condition):
    n=int(mask(cohort).sum());c=['clean','silence'].index(condition)
    def b(t,e,cond='clean'):return find('behavior',cohort=cohort,target=t,condition=cond,exit=NAMES[t][e])
    if i==1:
        m,r=b('mesh',2),b('recursive',1)
        return [f"<b>读图：</b>{COHORTS[cohort]}中，Clean完整出口为 MeSH {pct(m['correct']['mean'])}、Recursive {pct(r['correct']['mean'])}；Silence分别为{pct(b('mesh',2,'silence')['correct']['mean'])}、{pct(b('recursive',1,'silence')['correct']['mean'])}。",
            '<b>解释：</b>静音仍有较高准确率，模型可以使用题面、选项先验以及固定静音前端输出。它不是“没有任何音频token”的模型。',
            '<b>结论：</b>正确音频对完整模型有正向作用；仅凭绝对准确率不能定位第二遍到底在哪里使用了音频。']
    if i==2:
        a=find('interactions',cohort=cohort,path=PATHS[2][3]);d=find('interactions',cohort=cohort,path=PATHS[1][3]);r=find('interactions',cohort=cohort,path=PATHS[0][3])
        return [f"<b>读图：</b>第二遍收益对音频的配对交互：MeSH bridge {ci(a)}；MeSH direct {ci(d)}；Recursive {ci(r)}。",
            '<b>解释：</b>交互衡量“Clean下第二遍多改善多少”。MeSH在Silence仍有显著增益，说明第二遍收益并不全部依赖正确音频；不能把Clean与Silence增益比例当作声学/语言推理贡献率。',
            '<b>benchmark拆分：</b>MeSH音频增益交互在MMAR更明确：direct +4.40 pp、bridge +4.70 pp，区间均不跨0；MMAU分别为+0.20和+2.60 pp，区间均跨0。这是证据分布的描述，不能以“一组显著、一组不显著”代替两组差异的正式检验。',
            '<b>结论：</b>总体证据支持MeSH第二遍具有额外的输入音频依赖，但direct与bridge基线不同、分benchmark效应也不同。区间为逐项95%，direct总体交互下界接近零，应谨慎。']
    if i==3:
        z=find('transitions',cohort=cohort,path=PATHS[2][3],condition='clean')
        return [f"<b>读图：</b>Clean MeSH bridge→T2 有{z['corrected']}题错→对，也有{z['degraded']}题对→错，净增{z['corrected']-z['degraded']}题。",
            '<b>解释：</b>可以把第二遍称为答案的再次加工或净改善，但“refine”不应暗含逐题单调变好。提前出口本身还经过为完整路径训练的coda，存在输入分布偏移。',
            '<b>结论：</b>后续应同时研究纠错和退化两组，不能只选成功例子解释内部机制。']
    if i==4:
        z=find('probability_changes',cohort=cohort,path=PATHS[2][3],condition=condition)
        return [f"<b>读图：</b>{CONDS[condition]} MeSH bridge→T2：ΔNLL_vocab={z['nll_vocab']['mean']:+.3f}，由ΔNLL_choice={z['nll_choice']['mean']:+.3f}与Δ质量惩罚={z['mass_penalty']['mean']:+.3f}相加。",
            '<b>解释：</b>两种NLL都越低越好，Δ[−ln(letter_mass)]下降表示有效字母重新获得完整词表质量。NLL分解使用同一有效GT子集，不能用−ln(平均letter_mass)代替平均−ln(letter_mass)。',
            '<b>结论：</b>MeSH完整第二遍的重要现象是恢复答案字母格式/词表质量；在Silence下候选内部NLL仍可能恶化。普通循环Clean则同时出现准确率提升、NLL变差和熵下降，不能用“更确定”代替“更正确”。']
    if i==5:
        a=G('route',cohort)[c]
        return [f"<b>读图：</b>{CONDS[condition]}最终写入slot2的概率：Audio {pct(a[2,0,0,2],3)}、Options {pct(a[2,0,3,2],3)}、Decision {pct(a[2,0,8,2],3)}。Loop1写入更分散，读取则高度偏向slot2。",
            '<b>统计：</b>全部2000题Clean的90个预设区域差异，用按题Rademacher multiplier max-|t|构造同时95%区间，86项不跨零。差异并非只有随机噪声，但也要看效应大小：很多读概率都接近同一个槽。',
            '<b>结论：</b>存在明确区域分化与更强的阶段分工，尤其Loop2几乎统一写slot2。区域、位置和上下文混杂；不能给五槽分别命名为“音频槽/选项槽/答案槽”。Decision实际是末端可见padding位置。']
    if i==6:
        return ['<b>读图：</b>上图是同一条件下Loop2−Loop1的逐槽概率差，下图是同题Clean/Silence路由JSD；两种比较的基线不同。',
            '<b>解释：</b>阶段切换造成明显策略变化；正确音频与静音的路由变化在Audio区域更明显，文本区域均值往往较小。小路由JSD不表示hidden内容相同，因为路由权重和被加权向量是不同变量。',
            '<b>结论：</b>本实验支持“相对稳定的阶段路由骨架 + 内容状态随音频改变”的描述；缺少逐token数组，不能追踪某个具体音频时间片或某一选项字词的路由。']
    if i==7:
        a=G('route',cohort)[c,2,1,8];p=G('slot_proj',cohort)[c,2,8];rms=G('memory_rms',cohort)[c,3,8]
        return [f"<b>读图：</b>slot2 read概率{pct(a[2])}，沿总read方向投影{pct(p[2])}；slot4概率{pct(a[4])}，投影仅{pct(p[4])}。两个槽RMS分别为{rms[2]:.3f}和{rms[4]:.3f}。",
            '<b>解释：</b>实际读取是Σ r_b M_b。softmax只决定标量权重，槽向量尺度和方向会显著改变贡献；slot4虽然权重大，但向量很小。带符号投影份额不是概率，也不是信息量或因果影响。',
            '<b>结论：</b>当前checkpoint的最终Decision read在几何上主要由slot2承载。判断“槽位分工”必须同时看路由与向量，不能只画router热图。']
    if i==8:
        co=G('source_coef',cohort)[c,2,8];p=G('source_proj',cohort)[c,2,8]
        return [f"<b>读图：</b>最终Decision中E/P/C1/C2的有效系数约为{co[0]:.6f}/{co[1]:.3f}/{co[2]:.3f}/{co[3]:.3f}；沿read方向的C2投影为{pct(p[3])}，P和C1为{pct(p[1])}、{pct(p[2])}。",
            '<b>解释：</b>E是对应位置的初始embedding，P是prefix输出，C1/C2是两遍core输出。尤其Decision位置的E是padding embedding，不是原始音频向量。来源系数不要求和为1；投影取决于范数和方向，两者不能混用。slot0初始化后仍可写，不能当不可变原始锚点。',
            '<b>结论：</b>最终Decision读出的直接E项极小，而C2方向占主导。这不意味着“不再用原音频”：音频信息可以经前文注意力进入P/C1/C2；是否回看Audio位置的原始锚点，不能由Decision位置的E系数回答。']
    if i==9:
        cos=G('slot_cos',cohort)[c,3,8]
        return [f"<b>读图：</b>最终Decision的slot1–slot4平均余弦为{cos[1,4]:.6f}，slot1–slot3为{cos[1,3]:.6f}；它们很接近同一方向。slot2在第二遍写入后与其他槽拉开。",
            '<b>结构解释：</b>prefix后非零的slot1–4都只是同一P向量的不同标量倍数，因此其余弦为1是加性写入结构自然产生的结果。每个位置的五槽始终最多由E/P/C1/C2四来源张成。',
            '<b>结论：</b>更合适的表述是“不同阶段来源的不同混合与尺度”，不是“五个相互独立的语义记忆库”。高相似度也不等价于可安全删除某槽。']
    if i==10:
        a=L(cohort)[c];before=a[1,2,0];after=a[2,2,0]
        return [f"<b>读图：</b>slot2 lens候选正确率从{pct(before)}升到{pct(after)}，实际read从{pct(a[1,5,0])}到{pct(a[2,5,0])}。其他槽变化很小。",
            '<b>解释：</b>lens直接用原FinalNorm/head，没有后五层coda；候选argmax只比较几个字母，即使这些字母在完整词表中质量极低仍能给出预测。上图的正确率必须和下图质量一起读。',
            '<b>结论：</b>第二遍写入使slot2更可读，且实际read随之变化；但这既不是槽位必要性证明，也不能代替coda后的完整输出。prefix中零星高质量均值容易受尾部样本影响，下图采用平均log质量避免被少数题主导。']
    if i==11:
        a=np.asarray(S['layers']['mesh'][cohort]['loop_cos'])[c];b=np.asarray(S['layers']['recursive'][cohort]['loop_cos'])[c]
        return [f"<b>读图：</b>共享core最后一层的Decision两遍余弦：MeSH {a[8,-1]:.3f}，Recursive {b[8,-1]:.3f}；Audio分别为{a[0,-1]:.3f}、{b[0,-1]:.3f}。",
            '<b>解释：</b>两遍都在改变状态，模态区域的变化幅度不同。音频位置受因果mask限制，不能访问后面的问题和选项；其变化不能被称为问题驱动的回看。Options/Decision可访问前面的音频，但本轮未保存attention或做因果敲除。',
            '<b>结论：</b>可观测到不同区域的迭代加工，但无法凭余弦确定收益来自音频加工、文本推理还是协同。需要后续中途音频替换/选择性干预验证。']
    if i==12:
        return ['<b>读图：</b>按MeSH bridge→T2的纠错/退化/都对/都错分组，最终Decision中C2的投影份额都在相近范围，成功组并没有独占第二遍输出。',
            '<b>解释：</b>当前槽2与C2主导是原生计算模式，既承载有益更新也承载错误更新。本图是事后、描述性分组，不用它为因果链或预测器背书。',
            '<b>结论：</b>“第二遍被大量读取”与“第二遍正确refine”是两件事。下一步应寻找C2的内容差异，而非仅比较被读取的总量。']
    x=find('cross_model',cohort=cohort,kind='full_accuracy_mesh_minus_recursive',condition='clean')
    a=find('cross_model',cohort=cohort,kind='mesh_gain_minus_recursive_gain',mesh_early='mesh_t1_direct',condition='clean')
    b_=find('cross_model',cohort=cohort,kind='mesh_gain_minus_recursive_gain',mesh_early='mesh_t1_bridge',condition='clean')
    return [f"<b>读图：</b>Clean下MeSH相对Recursive的循环增益差：direct基线{ci(a)}，bridge基线{ci(b_)}；完整出口准确率差{ci(x)}。",
        '<b>解释：</b>较大的增益部分涉及较弱的MeSH提前出口，尤其bridge；不同模型的T1不是等价训练出口。这里比较的是两个独立训练checkpoint，不能排除初始化/训练历史混杂。',
        '<b>结论：</b>全部2000题中MeSH的Clean循环增益更大，但总体完整出口差异区间仍跨0。总体bridge基线的音频交互差有信号，direct基线的跨模型音频交互区间跨0；分benchmark结果以当前图为准，不支持无条件宣称MeSH在所有意义上显著优于普通循环。']


def table(headers,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+h(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+h(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def main():
    figures=HERE/'figures';figures.mkdir(exist_ok=True)
    pieces=[];chart_count=0
    for i,(func,title) in enumerate(zip(FIGS,TITLES),1):
        pieces.append(f'<section id="fig{i}"><div class="eyebrow">FIGURE {i:02d}</div><h2>{h(title)}</h2>')
        conditions=['clean','silence'] if i in range(4,13) else ['clean']
        for cohort in COHORTS:
            for condition in conditions:
                svg=func(cohort,condition)
                name=f'fig{i:02d}-{cohort}-{condition}.svg';(figures/name).write_text(svg,encoding='utf-8')
                show=cohort=='all' and condition=='clean'
                pieces.append(f'<div class="variant" data-cohort="{cohort}" data-condition="{condition if len(conditions)>1 else "any"}"'+('' if show else ' hidden')+'>')
                pieces.append(f'<div class="plot-meta">{h(COHORTS[cohort])}'+(' · '+h(CONDS[condition]) if len(conditions)>1 else ' · Clean / Silence对照')+'</div>')
                pieces.append('<div class="chart">'+svg+'</div>')
                pieces.append('<div class="explain">'+''.join('<p>'+p+'</p>' for p in interpretation(i,cohort,condition))+'</div></div>')
                chart_count+=1
        pieces.append('<button type="button" class="save-svg">下载当前图 SVG</button></section>')
    summaries=table(['结论','本次证据','解释强度'],[
        ['第二遍确实有净改善','Clean MeSH direct +9.40 pp；bridge +14.55 pp；Recursive +5.00 pp','行为事实；含提前出口分布偏移'],
        ['MeSH收益不全部依赖正确音频','Silence direct +7.10 pp；bridge +10.90 pp','输入对照；不能分配声学/语言因果比例'],
        ['MeSH有额外音频依赖','增益交互 direct +2.30 pp；bridge +3.65 pp','同题交互；direct边界较近、基线敏感'],
        ['阶段路由和slot2承载很突出','Loop2几乎统一写m2；最终Decision投影96.96%来自m2','原生描述性几何；不等于必要性'],
        ['C2主导不保证成功','最终Decision约79.89%投影来自C2；纠错/退化组均类似','不能把大读出量解释为正确推理'],
        ['五槽不是五种独立语义','m1–m4在prefix后共线；最终m1–m4部分高度相似','结构+几何证据；槽内容语义未被识别'],
        ['完整MeSH未明确胜过Recursive','Clean完整出口差 +2.10 pp，CI [−0.10,+4.35]','两个独立checkpoint，非架构因果结论']])
    nav=''.join(f'<a href="#fig{i}">{i:02d} {h(t.split("：")[0])}</a>' for i,t in enumerate(TITLES,1))
    models=[]
    for t,v in A['models'].items():
        models.append([t,v['counts']['questions'],v['behavior_decisions'],v['lens_decisions'],
            str(v['native_anchors']),f"{v['derived_metric_recalculation_max_abs']:.2e}",'未包含'])
    audit_table=table(['模型','题数','行为决策','lens','原生锚点','指标复算最大差','本地原数组'],models)
    method='''<section id="methods"><div class="eyebrow">METHODS & LIMITS</div><h2>方法、核验与解释边界</h2>
    <p>读取用户回传的两个target目录，未重新训练或推理；原文件只读。4,000条JSONL记录逐条验证原record_sha256，核对原manifest全部元数据、题序、选项槽和跨模型同题输入指纹。两模型run_config中的数据、推理源码和固定trace题单一致。原report均PASS、每条件8个观测/非观测锚点的49,152词表最大差为0，原运行报告的参数/persistent buffer前后摘要相等。这里验证的是回传记录与报告；本地未包含任何NPZ，无法独立复查已删除数组本身或重新计算hidden。</p>
    <p>行为与lens的候选概率、accuracy、候选熵和NLL等派生指标从保存的候选logits/词表logsumexp独立复算，最大差3.55×10⁻¹⁵，来自Linux/Windows数学函数舍入；采用5×10⁻¹¹绝对/相对容差。未保存完整词表logits，因此不能独立重建词表熵、top10或GT完整词表排名。原JSONL记录校验仍为严格SHA相等。行为总体、benchmark和组别均值与原summary重建一致（浮点精度内）。</p>
    <p>主要总体2000题= MMAU test-mini1000 + MMAR1000。5道MMAR GT不能唯一映射，保留在accuracy分母并计错；NLL与gold margin在有效GT上统计（总体n=1995，MMAU1000，MMAR995）。候选字母裸logits argmax为诊断accuracy，不是官方自由生成评分。不同题选项数不同，不能统一用25%作随机基线。</p>
    <p>Accuracy变化、概率变化及跨模型差值均按同题配对；以问题为重采样单位，5000次percentile bootstrap，seed1234，95%区间。不把token数当独立样本数；区域统计先题内token平均，再题间等权。普通行为区间为逐项CI、不统一做多重校正，探索性小效应应保守解读。RQ1另对预设3阶段×2方向×3区域对×5槽=90个总体Clean差异，用中心化Rademacher multiplier max-|t|构造同时95%区间（5000次、seed1234、临界值3.314），86项不跨0；详细数值在routing_contrasts.csv。</p>
    <p>零波形Silence仍经各自CED与已训练mapper产生126个音频token。不是删除音频token、清零embedding，也不是第一遍后替换memory。本轮只比较从输入开始的Clean/Silence，不能识别第二遍音频端/文本端的因果分工。静音分布偏移也可能影响比较。</p>
    <p>原生20物理层/30逻辑层：0…14,5…14,15…19。Recursive T1在第一遍后接coda；MeSH direct=read2(M1,H0)接coda，bridge=read2(M1,H1)接coda，完整T2=read2(M2,H1)接coda。bridge→T2保持最终query/router，但同时增加第二遍计算和第二次写入/读M2，是组合效应。所有提前出口仍使用完整路径训练的原coda，未训练专门提前退出头。</p>
    <p>Audio位置在文本之前，因果注意力不能看未来问题/选项；Question、Options、Decision的区域与位置/上下文混杂。全部2000题Decision=位置382，底层均为可见padding，没有输入答案token。MMAU perception/semantic/reasoning分组为项目自定义映射，非官方能力标签。</p>
    <p>槽位来源公式：M_b=1[b=0]E+wpre_b P+w1_b C1+w2_b C2；read的有效来源系数为r0、Σr·wpre、Σr·w1、Σr·w2。槽0可写，E不是不可变音频锚点。带符号投影份额=〈分量,total〉/‖total‖²，允许负数、不是概率或因果归因。NaN/零范数按原统计的有效数排除。来源系数、范数和投影不能相互替代。</p>
    <p>两模型来自独立训练checkpoint；任何跨模型差异与初始化/训练历史混杂。单槽lens的可解码性不证明原生必要性或充分性；需后续受控干预。图中数据足以支持本次区域/题级分析，但逐token热图、选项词级轨迹、100题完整来源重建、向量新投影以及新增probe需要原数组或重跑。本报告目录的mesh_compact.npz/recursive_compact.npz仅整理JSONL已有的区域统计，不是缺失原数组的恢复。</p></section>'''
    next_steps='''<section id="next"><div class="eyebrow">WHAT TO TEST NEXT</div><h2>下一步：优先检验两个仍未识别的因果环节</h2>
    <ol><li><b>第一遍后只替换Audio位置全部槽为配对Silence状态，再运行原生第二遍。</b>保持文本槽、位置、router和后续执行一致，分别比较完整Clean/输入Silence/中途Audio替换。普通循环做对应Audio hidden替换对照。这才能检验“第二遍收益是否需要当前Audio状态”，不能用本轮输入静音替代。</li>
    <li><b>仅在第二遍敲除Options/Decision→Audio attention。</b>分开做Options、Decision和二者联合，保持其他位置和阶段原生；结合上一步定位跨模态信息通路。Audio端不能读后面的选项，这个时间顺序必须保留。</li>
    <li><b>slot2优先做小幅、有对照的内容干预，而非直接给槽贴语义标签。</b>先比较第二遍写入的内容与步级均值写入、或配对Silence的C2内容，分别记录准确率/NLL/letter_mass、纠错及退化。路由权重和向量幅度分别控制，避免把m4高读权误读成高贡献。</li></ol>
    <p>这些是后续实验建议，本报告没有执行任何消融或新推理。</p></section>'''
    html='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mizar S1 CED · 两遍与五槽内部分析</title>
    <style>
    :root{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;color:#20334a;background:#f1f4f8;font-size:16px;line-height:1.8}*{box-sizing:border-box}body{margin:0}main{max-width:1240px;margin:auto;padding:38px 30px 80px}h1{font-size:38px;line-height:1.4;margin:12px 0 20px;letter-spacing:-.6px}h2{font-size:25px;line-height:1.5;margin:8px 0 20px}h3{font-size:19px}p{margin:12px 0}.eyebrow{font-size:12px;letter-spacing:2px;color:#526a85;font-weight:700}.lead{font-size:19px;max-width:1030px}.badge{display:inline-block;padding:4px 12px;background:#e3f2ed;color:#10634f;border-radius:5px;font-size:13px;margin-right:8px}.badge.warn{background:#fff0dc;color:#80501e}.facts{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:25px 0}.fact{background:#fff;border-radius:9px;padding:16px 20px}.fact strong{font-size:28px;display:block;color:#254e91}.fact span{font-size:13px;color:#5e7084}.controls{position:sticky;top:0;z-index:5;background:#e9eef5f5;backdrop-filter:blur(8px);padding:13px 18px;border-radius:7px;display:flex;flex-wrap:wrap;gap:16px;align-items:center;border:1px solid #d5dfec;margin:28px 0}select,button{font:inherit;font-size:14px;border:1px solid #b9c8da;border-radius:5px;padding:5px 9px;background:#fff;color:#213850}button{cursor:pointer}.controls span{font-size:12px;color:#536983}.toc{display:flex;gap:8px 17px;flex-wrap:wrap;margin:24px 0}a{color:#285b9c}section{background:#fff;border-radius:10px;padding:30px;margin:25px 0;scroll-margin-top:95px;box-shadow:0 2px 13px #21385006}.plot-meta{font-size:13px;color:#4c627c;border-bottom:1px solid #e4eaf2;padding-bottom:8px}.chart{overflow-x:auto;margin:12px 0}.chart svg{display:block;width:100%;height:auto;min-width:760px}.explain{border-left:3px solid #ccdbed;padding-left:19px;margin:14px 0 20px}.explain p{margin:8px 0}.save-svg{font-size:12px;padding:5px 12px;color:#546b87}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:11px 12px;border-bottom:1px solid #e4eaf2;vertical-align:top}th{background:#f2f6fb;font-weight:600}.table-wrap{overflow:auto}details{margin:15px 0}summary{cursor:pointer;font-weight:600}.file-list{font-size:14px}code{background:#edf2f7;padding:2px 5px;border-radius:3px;font-size:13px}footer{font-size:13px;color:#526a80;margin-top:30px}li{margin:12px 0}[hidden]{display:none!important}.note{padding:16px 19px;background:#f6f1e7;border-radius:6px;color:#6b5427}.small{font-size:13px;color:#526981}
    @media(max-width:760px){main{padding:20px 12px}h1{font-size:29px}h2{font-size:22px}section{padding:20px 14px}.facts{grid-template-columns:repeat(2,1fr)}.controls{gap:8px;position:static}.chart svg{min-width:760px}.lead{font-size:17px}}
    @media print{body{background:#fff}main{padding:0;max-width:none}.controls,.save-svg,.toc{display:none}.chart svg{min-width:0}section{box-shadow:none;padding:10px 0;border-radius:0;break-inside:avoid-page}.facts{grid-template-columns:repeat(4,1fr)}a{color:inherit}.explain{font-size:12px}h1{font-size:28px}}
    </style></head><body><main>
    <div class="eyebrow">MIZAR S1 CED · STEP 17313 · NATIVE TWO-PASS / FIVE-SLOT ANALYSIS</div>
    <h1>第二遍在做什么，五个槽如何参与？</h1>
    <span class="badge">回传逐题记录已核验</span><span class="badge warn">原始NPZ未包含 · 未重跑推理</span>
    <p class="lead">MeSH第二遍带来更大的净纠错，但收益并不全部依赖正确音频。内部呈现强烈的阶段路由与slot2承载：最终Decision的向量几何主要由第二遍输出C2构成，而五槽并未表现为五种彼此独立的语义记忆。</p>
    <div class="facts"><div class="fact"><strong>+14.55 pp</strong><span>Clean MeSH bridge→T2净增</span></div><div class="fact"><strong>+3.65 pp</strong><span>上述收益的Clean−Silence交互</span></div><div class="fact"><strong>96.96%</strong><span>最终Decision的slot2投影份额</span></div><div class="fact"><strong>79.89%</strong><span>最终Decision的C2来源投影份额</span></div></div>
    <p class="small">以上为全部2000题；投影份额是几何量，不是信息量或因果贡献率。最终MeSH与Recursive正确率为47.2%和45.1%，其差异95%区间仍跨0。</p>
    <div class="controls"><label>题目范围 <select id="cohort"><option value="all">全部2000题</option><option value="mmau">MMAU1000</option><option value="mmar">MMAR1000</option></select></label><label>内部观测条件 <select id="condition"><option value="clean">Clean 正确音频</option><option value="silence">Silence 零波形</option></select></label><span>行为对照始终展示两条件；条件切换作用于图4–12。默认值的完整解读见每张图下方。</span></div>
    <nav class="toc" aria-label="图表目录">'''+nav+'''<a href="#methods">方法与边界</a><a href="#next">下一步</a></nav>
    <section><div class="eyebrow">FINDINGS AT A GLANCE</div><h2>先区分行为事实、内部描述与因果结论</h2>'''+summaries+'''<p class="note">五槽研究本轮能回答“怎样读写、几何上读到了什么、哪些状态能解码答案”；无法单独回答“移除某槽/某模态通路会怎样”。本报告不会将观察相关性写成干预结果。</p></section>'''+''.join(pieces)+method+'''<section id="audit"><div class="eyebrow">DATA AUDIT</div><h2>数据完整性与可复核文件</h2>'''+audit_table+'''<p>4,000条逐题记录、20,000个行为决策、72,000个MeSH lens；同一2000题两模型输入一致。每模型5道GT歧义题均在MMAR；无题面截断，全部Decision为padding。原始数组缺失不会删除JSONL中的区域统计或lens结果，但本次审计不等同原collect的完整数组验收。</p>
    <details><summary>源目录与复现方式</summary><p><code>C:/Xlance/assets/InnerAnalysis/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1</code></p><p>在本报告目录依次运行 <code>python -B extract.py</code>、<code>python -B statistics.py</code>、<code>python -B report.py</code>。仅需已有NumPy，不联网、不加载模型。audit.json记录所有回传JSON/CSV/JSONL的原始SHA与大小。</p></details>
    <ul class="file-list"><li><a href="audit.json">逐题核验与源文件SHA</a> · <a href="statistics.json">全部统计数值</a></li><li><a href="gains.csv">循环增益CI</a> · <a href="interactions.csv">音频依赖交互CI</a> · <a href="cross_model.csv">跨模型配对差异</a> · <a href="transitions.csv">纠错/退化计数</a></li><li><a href="probability_changes.csv">NLL/质量变化分解</a> · <a href="routing_contrasts.csv">90项路由同时区间</a> · <a href="lens_changes.csv">lens配对变化</a></li></ul></section>'''+next_steps+'''<footer>由回传记录生成 · 无新训练/推理 · 离线单文件HTML，全部图内嵌，打开不依赖网络。旁侧SVG/JSON/CSV用于导出与复核。</footer></main>
    <script>
    const cohort=document.getElementById('cohort'),condition=document.getElementById('condition');
    function update(){document.querySelectorAll('.variant').forEach(v=>{v.hidden=v.dataset.cohort!==cohort.value||(v.dataset.condition!=='any'&&v.dataset.condition!==condition.value)});}
    cohort.addEventListener('change',update);condition.addEventListener('change',update);
    document.querySelectorAll('.save-svg').forEach(button=>button.addEventListener('click',()=>{const section=button.closest('section');const svg=section.querySelector('.variant:not([hidden]) svg');if(!svg)return;const blob=new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=section.id+'-'+cohort.value+'-'+condition.value+'.svg';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}));
    </script></body></html>'''
    html='\n'.join(line.rstrip() for line in html.replace('</section>','</section>\n').splitlines())+'\n'
    (HERE/'mizar-native-slots-analysis.html').write_text(html,encoding='utf-8',newline='\n')
    print(json.dumps({'report':str(HERE/'mizar-native-slots-analysis.html'),'svg_variants':chart_count,'bytes':len(html.encode('utf-8'))},ensure_ascii=False))


if __name__=='__main__':main()
