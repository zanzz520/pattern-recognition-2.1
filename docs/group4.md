# 第四组 · Step 2 跨模态检索

第四组使用根目录 evaluate_retrieval.py。mimic_pipeline/retrieval.py 负责基础评估，group4.py 负责整批复核与配对统计，retrieval_report.py 负责图表和案例。第三组提供 prompt_ensemble.py 和独立的固定预算消融。固定预算结果不并入主表。

## 输入与运行

按 README 准备依赖、共用配置、outputs/Step0 的 indices、features 和 outputs/Step1/training 的 12 份主实验权重。随包提供展示图和 Step0/checks/data_audit/image_integrity.csv。保留 mimic_pipeline/top5.html 模板。无需预先运行第三组检索。

```powershell
python evaluate_retrieval.py --group4 --split val
python evaluate_retrieval.py --group4 --split test
```

CPU 重投影所有方法并计算相似度，稳定降序排序，同分按候选顺序。若旧评估目录中有完整特征、候选顺序及排名，则对照指纹、向量与原始排名的 1e-6 分数容差。历史记录仅用于校验。runtime.csv 为本次 CPU 投影、相似度计算、双向排序和前五提取的总秒数，不含主干、磁盘读取和绘图，单次计时不作为速度基准。

## 交接清单

- 第五组使用 val/query_ranks.csv，按 method、seed、prompts、direction 和 query_id 对齐验证集几何特征。R0 的 seed 留空。以 query_id 对应 study_id。
- 总报告引用 test/analysis.md、summary.csv、paired.csv。overall.png 展示原文均值与种子、Recall@1–50，intervals.png 展示区间，turnover.png 展示提示前五进出。H1 用高低频增益差，H2 结合几何，H3 为五版本减原文。
- 双向展示打开 top5.html。可在固定候选库内切换方向、方法、种子、文本版本、查询和命中类型。默认 B、42、原文，取固定顺序中首个第 2–5 名命中的查询。每行 top5.csv 保存五个返回检查与分数，正确项未命中时单列其名次和余弦。example_I2T.png 和 example_T2I.png 是本次浏览器截图，页面更新后需重新截图。
- rank_changes.csv 是方法与提示的配对变化，overlap 为前五交集数量除以 5。subgroups.csv 保留共病互斥分组与原文截断分层，separation.csv 提供正确项与其他候选平均余弦及排序胜率。ranking_changes.csv 仅记录历史复核差异。
- 所有逐样本、报告及影像仅限授权环境。页面本地运行，无外部服务，复制整个 Step2 目录时也需保留相对图片路径。

## 交付路径

### 本地胸片

验证集和测试集分别从同级 `images/` 读取 500 张展示图。解压整个项目后可离线打开 index.html 和 top5.html。展示图长边不超过 1024 像素，JPEG 质量 85，仅用于展示，不能替代原始模型输入。

每个集合的 images.json 记录原图和展示图的独立 SHA-256。重新运行优先核对包内图片与清单，只有首次创建展示图才需要原始 subset。正式评估仍使用原有特征。案例左图是图搜文查询，右图是以正确报告为查询的文搜图 Top1。

| 文件 | 内容 |
|---|---|
| index.html | 离线报告，与同目录图片一起使用 |
| candidate_order.csv、query_ranks.csv | 双向共用顺序与逐查询正确项、Top1、AP、排名 |
| metrics.csv、summary.csv | 分种子原始指标、按方法与提示数及方向和类别汇总的均值及样本标准差。R0 单次运行，标准差留空 |
| paired.csv | 患者配对差值和区间，数值均为比例。H1 查看 high-low，H2、H3 查看 all |
| frequency.png、prompts.png | 原文高低频和全体提示对照，误差棒为种子样本标准差 |
| cases.csv、case_ranks.png | B 的 5 个命中和 5 个未命中，A–D 同查询排名与原文对照 |
| review.csv | 按 query_id 和 candidate_id 对应的中文文本复核 note，保留此本地文件。缺少时失败案例标为待核对 |
| runtime.csv、audit.json、ranking_changes.csv | 耗时、指纹、原始与重算排名或 Top1 不同的记录 |

分组使用 Step 0 的训练集阳性频次，多病查询可以重复归组。R@k 为正确名次不超过 k 的比例，mAP 为正确名次倒数的均值。先对同患者的方向和种子取均值，固定候选库，患者配对重采样 1000 次。高低频使用同一轮抽样，保留组间重叠。H2 仍需结合第五组结果解释。

案例按固定索引挑选。B、种子 42、原文图搜文命中与未命中各选五例，各优先取低频、高频、其余、名次 2–5、名次大于 10 的未选首例，无匹配则取余下首例。成功组最后两项按回退规则选取。文本复核为报告间描述差异分析，不能从排名推断训练负例的因果作用。没有包内展示图及原始图片时仅展示真实报告和排名。
