## 2026-12-19：Mizar S1 CED两遍/五槽回传记录分析，13组离线HTML图表，无需重跑

用户将记录包放至C:/Xlance/assets/InnerAnalysis/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1，要求基于可视化逐图解释并以HTML交付。原MeSH arrays误删无备份；用户选择不重跑。本地包两模型均无原始arrays，仍有全部JSONL/JSON/CSV。只读提取并校验源文件，新增analysis_reports/mizar_ced_native_slots_report，原训练/推理/恢复源码不修改，未新训练推理、联网下载、自动Git提交或远程操作。

两target报告PASS各2000题，合计4000逐题记录/8000原生两条件轨迹/20000行为决策/72000MeSH lens。逐条record_sha256严格校验，metadata/题序与manifest一致、跨模型2000题两条件输入指纹一致、run_config数据/推理sources/100trace题单一致；每模型每条件8原生全词表锚点最大差0，原报告参数buffer前后摘要一致。5道MMAR GT歧义保留accuracy分母计错，NLL/margin总体有效1995；全部Decision在原可见padding382、0题截断。派生候选指标独立复算最大差3.55e-15（Linux/Windows libm舍入，容差5e-11；原记录SHA不放宽），与原summary均值匹配。另独立核192000行路由CSV/72000行lens CSV、Decision来源系数公式最大差0、投影份额和误差6.38e-8、分量RMS/质量分解通过，21份回传源文件SHA保持。原始数组缺失，完整collect/hidden复算不可验证，未冒称完整数组验收PASS。

主要统计按题配对bootstrap5000次seed1234/percentile95%，主要行为区间逐项未多重校正。Clean增益：MeSH direct9.40pp[7.0,11.75附近]、bridge14.55pp，普通循环5pp；Silence MeSH direct7.10pp/bridge10.90pp。Clean增益−Silence增益：direct2.30pp[.10,4.65]、bridge3.65pp[1.50,5.90]，普通循环.70pp[-1.20,2.60]；direct边界接近0谨慎。分benchmark MeSH交互MMAR direct4.40/bridge4.70pp区间不跨0，MMAU .20/2.60pp均跨0；不以一组显著另一组不显著代替异质性检验。MeSH相对普通循环Clean增益差direct4.40pp[1.35,7.45]、bridge9.55pp[6.35,12.90]；最终完整出口47.2% vs45.1%，差2.10pp[-.10,4.35]跨0。独立训练权重及不同提前出口混杂保留；不宣称架构因果优越。

RQ1：三阶段/两方向/Audio-Options-Decision三对/五槽预定90总体Clean区域差用按题中心化Rademacher multiplier max-|t|同时95%区间，5000次seed1234/临界3.314，86项不跨0。但阶段分工更突出：最终write几乎统一slot2，读策略在Loop1高度偏slot2、最终仍以slot2/slot4为主；区域差受位置与上下文混杂，不称五个模态专家。Clean/Silence路由差与向量内容变化分别解释。

RQ3重要结果：Clean最终Decision read slot2概率57.70%但几何投影份额96.96%，slot4概率38.47%但投影仅.57%，两槽RMS7.277/.074；读权重不能当实际贡献。四来源最终Decision系数E/P/C1/C2约.000110/.249/.107/.577，实际C2沿read投影79.89%、P6.52%、C1 13.60%。Decision的直接E是padding embedding，不是原始音频锚点，不能用其微小系数声称不回看音频；slot0持续加性可写。每位置五槽至多由四来源张成；prefix后slot1–4共线，最终slot1与slot4余弦.999928，不能假设五种独立语义。slot2 lens29.65→38.25%、read29.60→38.20%，coda后47.20%，直接lens词表字母质量极低；可读性与原生必要性分开。纠错/退化/都对/都错组C2投影均近80%，主导不保证正确refine。

HTML含13组图、66份SVG视图与逐图读法/解释/结论，可切换全部/MMAU/MMAR、内部Clean/Silence并导出SVG；单HTML约1MB、离线内嵌无网络依赖。说明RQ2输入静音不能定位第二遍音频/文本因果分工，Audio因果mask不能读后文题选项、lens/几何不是干预；提出中途Audio槽替换和第二遍Options/Decision→Audio attention干预但未执行。Edge无界面检查6种组合、下载、无脚本错误/外网请求/文本越界、390px窄屏无整页溢出。输出mizar-native-slots-analysis.html，旁有CSV/JSON/SVG/复现代码/审计；compact NPZ只是JSONL区域统计缓存，不是恢复原数组。本条仅前插保留写入前最新RM原字节。

