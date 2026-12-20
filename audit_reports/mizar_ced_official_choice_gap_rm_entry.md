## 2026-12-20：核对Mizar非循环Base/MeSH官方生成与受限字母诊断，分数反转集中MMAR二选题

用户质疑MeSH相对Baseline诊断略高、过去官方却较低，提供C:/Xlance/assets/InnerAnalysis/MizarAnaysis/base及mesh。只读四组step17313官方raw_generations/predictions/run_config/evaluation_report/scorer日志，连接同目录mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1/base和mesh逐题记录。新增analysis_reports/mizar_ced_score_gap，原推理/训练/评分与上份内部报告不修改，不新训练推理。

首先明确上份原生两遍/五槽报告的45.1%是普通循环Recursive，不是非循环Base46.9%；与MeSH47.2%的比较对象不同。真正Base vsMeSH受限诊断MMAU54.4/54.1%、MMAR39.4/40.3%、全部46.9/47.2%；官方生成MMAU51.9/51.2%、MMAR40.3/38.4%、全部46.1/44.8%。模型差的按题配对bootstrap5000/seed1234：诊断MeSH−Base+.30pp[-2.05,2.75]，官方−1.30pp[-3.60,1.15]，均跨0，且独立训练checkpoint，不能宣称已超越或架构显著落后。

四组原report PASS各1000生成/0跳过，checkpoint/runtime SHA与诊断一致；原题目记录/选项/GT/prompt逐题一致，两个官方scorer本地源码SHA与run_config相同。AST抽取原string_match函数本地复评精确复现Base519/403和MeSH512/384。所有4000题的实际首生成token ID都等于对应诊断的完整词表argmax ID，故能直接定位受限argmax与原生选择区别，不用猜设备数值变化；旧官方4090/诊断3090仍披露，旧生成无waveform/prefix SHA，不能声称原输入向量逐值同一。全部有效首字母均与受限选择ID一致；有1题Base首d为音名正文非d)标签但两口径都错，不影响准确率桥接。

主要格式现象：MeSH82题首token不在有效选项字母中（80二选、2三选，皆d），Base44题；其中原受限诊断正确的MeSH53/Base15题，使实际开头标签正确数944→891与938→923。非法标签仍可能配正确正文，官方不直接判标签，所以不能把53直接叫官方损失。MMAR171二选题受限Base84/MeSH83，实际标签69/39，官方96/76，差20；整MMAR差19，其他题型合计MeSH反多1。具体如nAQGyJjR8X8：GTNo，Base受限Yes却生成d)no官方对，MeSH受限No却生成d)yes官方错。MMAU两选MeSH24/27、Base3/27，而大部分四选Base535/948、MeSH509/948，需保留题型混合解释，不称所有题型MeSH优。

官方string_match是lowercase后regex词集合，要求包含所有GT词且不含错误选项独有词；不解析标签、不保词序/重复。正确a)中的a可能命中错误选项冠词a，去掉前缀Base922→952（+30）、MeSH896→922（+26），反而Base多受影响4题，并非MeSH落后主因。固定桥接：Base938→923→941→952→922，MeSH944→891→907→922→896；依次为受限槽GT/实际生成标签GT/标签对应标准正文官方/实际去标签正文官方/原完整官方。步差Base−15,+18,+11,−30；MeSH−53,+16,+15,−26。初始MeSH多6题，经首标签关变少32题，后续正文和评分合计回补6题，终少26。B/C是固定顺序评分反事实，非唯一机制因果贡献。

直接诊断→官方双向统计：Base938−55+39=922；MeSH944−71+23=896。MeSH71个由对变错互斥原因13非法首token且最终正文错、32正确标签但正文变化/额外解释、26前缀污染；Base对应7/18/30。反向得分包含重复选项/同词不同序或正文与标签不一致，不能只报告扣分。五道GT未唯一映射MMAR在两模型官方也全错，不是反转来源。HTML含全体/MMAU/MMAR对照桥接/配对CI、二选拆分、四个真实样本和限定结论；支持文件analysis.json、summary/decomposition/paired_differences/breakdown CSV、4000条joined_questions.jsonl与复现脚本。36份输入文件SHA保持；独立桥接恒等式/前缀污染/有效首token等价核对通过，Edge离线无脚本错误/网络请求/文本越界、390px无整页溢出。

交付analysis_reports/mizar_ced_score_gap/mizar-official-vs-choice-score.html。建议分别报告受限字母诊断与原始生成官方score，另列合法标签率/正文一致性/二选四选分组；若做规范化输出或受限解码需新协议独立报告，不覆盖官方结果。本轮不自动Git提交、不访问远程或改旧eval，RM仅前插保存写入前最新内容。

