# Mizar S1 CED 原生两遍与五槽观测：回传记录分析

直接打开 `mizar-native-slots-analysis.html`。单文件内嵌全部66个SVG视图，无需网络；
13组图表逐一配有读图、解释、结论，可切换全部/MMAU/MMAR及内部Clean/Silence条件。
每张图可下载当前SVG。分享HTML即可阅读，旁侧文件用于原始统计复核。

本报告只读分析本地 `C:/Xlance/assets/InnerAnalysis/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1`。
没有重新训练或推理，没有修复/重建缺失的原始MeSH数组。此次回传包实际上不含两模型的原始arrays，
因此完整原collect的数组审计不可执行；保留的JSONL/CSV足够支持本报告所有图表。

数据校验：两target报告PASS，各2000题；4000条checksummed逐题记录、20000行为决策、72000个MeSH lens。
同题两条件的模型间输入指纹全部一致；逐题元数据与manifest匹配；每条件8个原生全词表对齐锚点最大差0。
5道MMAR GT不唯一映射保留计错，NLL/margin有效总体n1995；全部2000题Decision为原生可见padding位置382。
派生概率/指标跨平台复算最大差3.55e-15，原记录SHA严格匹配。

主要发现（全部2000题）：

- Clean第二遍净增：MeSH direct9.40pp、bridge14.55pp，普通循环5.00pp。
- Silence下MeSH仍增7.10pp/10.90pp；Clean增益−Silence增益为2.30pp/3.65pp，普通循环0.70pp。
  输入音频依赖交互在MMAR证据更明确；不能把剩余静音收益当纯文本因果贡献。
- 最终Decision读slot2概率57.70%，实际带符号槽分量投影96.96%；slot4概率38.47%，投影仅0.57%。
  路由权重不等于实际向量贡献，也不等于因果影响。
- 最终Decision的C2来源投影79.89%；P6.52%、C1 13.60%。Decision的E是padding embedding，
  不能以它的直接系数回答是否访问了Audio位置的原始锚点。
- 最终slot1与slot4平均余弦0.999928；五槽至多由对应位置E/P/C1/C2四来源张成。
  更适合描述为阶段来源的不同混合/尺度，不能直接给五槽贴五种语义标签。
- slot2直接lens正确率29.65%→38.25%，原生read29.60%→38.20%；完整coda后47.20%。
  lens字母质量很低，可读性不证明原生必要性或充分性。
- MeSH和普通循环Clean完整出口差2.10pp，配对95%CI[-0.10,4.35]仍跨0。
  两模型独立训练，不能单独归因于架构。

按题配对percentile bootstrap5000次/seed1234。主要行为区间逐项未多重校正；
RQ1预定90项总体Clean区域差另做按题Rademacher multiplier max-|t|同时95%区间，86项不跨0。
区分统计上的区域分化、位置/上下文混杂和真正的模态因果分工。

复现（在本报告目录，已有Python/NumPy即可）：

```powershell
python -B extract.py
python -B statistics.py
python -B report.py
python -B validate.py
```

`extract.py`读取原JSONL与metadata，逐条校验、提取题级/区域统计；`statistics.py`算配对区间/来源与路由汇总；
`report.py`生成离线HTML/66份SVG；`validate.py`复查原文件未变化、CSV/JSONL一致、Decision来源系数公式、
分量RMS/投影和NLL质量分解。`mesh_compact.npz`/`recursive_compact.npz`仅缓存已保存的区域统计，
不是原始hidden或原始逐token数组的恢复。

`analysis-validation.json`：192000行路由CSV与72000行lens CSV匹配；21份回传原文件SHA保持；
Decision有效来源系数独立代数复算最大误差0，投影份额之和最大误差6.38e-8。
`browser-validation.json`：Edge离线验证6种切换组合、SVG下载，无JS错误/外网请求/文本越界，390px窄屏无整页溢出。

原推理/训练/恢复源码均未修改，未自动stage/commit/push。报告内的下一步干预建议尚未执行。
