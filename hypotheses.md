# H1—H3 实验假设与预先约定

数据：固定 5000 名患者，train/val/test=4000/500/500，划分种子 42。
训练种子：42、43、44。频数组仅依据训练阳性数固定，见 [frequency_groups.json](outputs/indices/frequency_groups.json)。

方法：R0 为冻结的 MedCLIP 原始表征；A 为普通负样本、普通度量头；B 为难负样本、普通度量头；C 为普通负样本、共享/私有度量头；D 为难负样本、共享/私有度量头。C/D 的检索使用共享分支。

## H1：难负样本对高频病种的收益大于低频病种

- 比较组：B−A、D−C；保持数据、候选库、优化器、训练预算和提示数量一致。
- 主指标：I2T 与 T2I Recall@5 的均值。比较高频组增益与低频组增益的差值。
- 辅助指标：分组 Recall@1/10、mAP、查询数，以及难负样本相似度与标签重合率。
- 预期方向：高频组增益大于低频组。多病查询可进入多个组，报告查询计数。
- 最终判断：**证据不足**。test 上高频增益减低频增益，B−A 为 −0.71 个百分点，95% 区间 [−5.51, +4.11]；D−C 为 −1.87，[−7.76, +3.15]。两区间均跨零。B−A 整体 R@5 增加 2.30 个百分点不等于高频相对收益更大。
- 几何解释：val 中 B−A 的类内/类间距离同步增大，D−C 多为同步减小，并未共同形成类内收紧、类间扩大。低频样本较少且与高频共病重叠，不作采样频率的因果归因。
- 证据：[test 配对统计](outputs/paired.csv)、[类别距离差值](outputs/Step3/h1_class_distance_deltas.csv)、[类别距离图](outputs/Step3/report/figures/04_class_distances.png)、[配对差图](outputs/Step3/report/figures/05_h1_deltas.png)、[案例](outputs/Step3/report/figures/case_H1.png)。

## H2：共享/私有分支改善跨模态区分度

- 比较组：C−A、D−B；保持负样本采样与提示设置一致。
- 主指标：双向 Recall@5 均值及 mAP。
- 解释指标：共享空间对齐、配对余弦距离、类内/类间距离比、模态间隙、每维标准差与奇异值谱；同时检查私有分支是否保留方差。
- 预期方向：检索改善、共享空间对齐改善且区分度不下降。不能只凭对齐或二维图认定假设成立。
- 最终判断：**完整假设证据不足；普通负例条件下的检索子结论支持**。test C−A 的双向 R@5 增加 1.77 个百分点，95% 区间 [+0.63, +2.93]；mAP 约 +0.99，[+0.33, +1.66]。D−B 的 R@5 为 −0.23，[−1.27, +0.87]；mAP 约 −0.14，[−0.76, +0.49]，证据不足。
- 几何解释：C 共享分支相对 A 的均匀性、有效秩与高低频距离比改善，但 Alignment 增加约 0.105，并非配对更接近。C/D 私有文本的 256 维中平均约 251 维 std<0.001，私有方差未保留。因此不能将 C−A 检索提升等同于“所有设置都改善对齐并防止坍缩”。
- 证据：[test 配对统计](outputs/paired.csv)、[共享/私有对照](outputs/Step3/shared_private_comparison.csv)、[谱与方差表](outputs/Step3/report/tables/spectral.csv)、[方差图](outputs/Step3/report/figures/03_private.png)、[案例](outputs/Step3/report/figures/case_H2.png)。

## H3：冻结权重的五版本提示集成改善检索

- 比较组：分别在 R0、A、B、C、D 内比较五版本与原文单版本。
- 主指标：双向 Recall@5 均值；辅助报告 Recall@1/10、mAP、配对距离与逐查询排名。
- 五版本：原文，以及分别添加 Chest X-ray findings:、Radiology findings:、Chest radiograph report:、Imaging observations: 前缀；正文不改。
- 集成方式：逐版本经过对应方法的文本头，L2 归一化、求均值后再次归一化；不更新任何权重。
- 预期方向：五版本检索指标改善。
- 最终判断：**证据不足**。test 上 R0/A/B/C/D 的双向 R@5 配对差值依次为 +0.10/−0.10/−0.03/+0.27/+0.03 个百分点，95% 区间依次为 [0.00,+0.30]/[−0.60,+0.37]/[−0.53,+0.43]/[−0.30,+0.83]/[−0.50,+0.63]，均包含零，mAP 区间也均跨零。该结论只针对本次固定五版本，不代表所有提示都无效。
- 几何解释：val 中 A—D 的距离差与排名差 Spearman 相关约 0.632—0.667，R0 为 0.482；局部关联不等于整体增益。两种差值均定义为五版本减原文，负排名差为改善。重复方向/种子记录不是独立患者。
- 证据：[正式 test 配对统计](outputs/paired.csv)、[H3 全部检索差值](outputs/Step3/report/tables/test_h3.csv)、[距离—排名图](outputs/Step3/report/figures/08_h3_distance_rank.png)、[相关统计](outputs/Step3/h3_query_correlation_summary.csv)、[案例](outputs/Step3/report/figures/case_H3.png)。

## 统一统计与交付

val 用于开发、早停及固定集合的几何分析；test 用于最终报告。各方法保持候选库和候选 ID 顺序一致。同检查配对为唯一相关项。

三个训练种子报告均值±样本标准差（ddof=1）；双向结果先按同种子平均方向，再汇总种子。主要方法差值采用第四组患者配对 bootstrap 1000 次，随机种子42，固定候选库、仅对查询重采样，报告95%区间。方向及种子先在患者内合并，区间不包括重训练不确定性，也未作多重比较校正。本次核对了正式test汇总及区间表点估计，区间端点复用交付结果，未声称重算。

分步提示筛选的固定预算 Top20 与冲突候选优先实验单列，不与解耦开关混合归因；筛选只使用训练数据。

## 第五组 B 最终交付

- [表征空间量化分析专章（Word）](outputs/Step3/report/representation_analysis.docx) · [Markdown](outputs/Step3/report/representation_analysis.md)
- [完整假设校验文档（Word）](outputs/Step3/report/hypothesis_validation.docx) · [Markdown](outputs/Step3/report/hypothesis_validation.md)
- [主要差值区间图](outputs/Step3/report/figures/10_test_intervals.png) · [完整检索差值表](outputs/Step3/report/tables/test_effects.csv)
- [输入路径映射](outputs/Step3/report/inputs.json) · [输入哈希与核对范围](outputs/Step3/report/report_audit.json)

本次按用户明确要求将报告正文和病例附件所在的outputs/Step3/report/一并纳入Git，病例材料仍仅限获授权成员使用。本交付不含PPT、完整实验报告或文献综述。上传后部分文件位于outputs根目录：metrics/summary/paired为test，query_ranks/top5为val，读取时按内容区分集合。
