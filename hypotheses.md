# H1—H3 实验假设与预先约定

数据：固定 5000 名患者，train/val/test=4000/500/500，划分种子 42。
训练种子：42、43、44。频数组仅依据训练阳性数固定，见 [frequency_groups.json](outputs/Step0/indices/frequency_groups.json)。

方法：R0 为冻结的 MedCLIP 原始表征；A 为普通负样本、普通度量头；B 为难负样本、普通度量头；C 为普通负样本、共享/私有度量头；D 为难负样本、共享/私有度量头。C/D 的检索使用共享分支。

## H1：难负样本对高频病种的收益大于低频病种

- 比较组：B−A、D−C；保持数据、候选库、优化器、训练预算和提示数量一致。
- 主指标：I2T 与 T2I Recall@5 的均值。比较高频组增益与低频组增益的差值。
- 辅助指标：分组 Recall@1/10、mAP、查询数，以及难负样本相似度与标签重合率。
- 预期方向：高频组增益大于低频组。多病查询可进入多个组，报告查询计数。
- 最终判断：**证据不足**。test 上高频增益减低频增益，B−A 为 −0.71 个百分点，95% 区间 [−5.51, +4.11]；D−C 为 −1.87，[−7.76, +3.15]。两区间均跨零。
- 几何解释：val 中 B−A 的类内/类间距离同步增大，D−C 多为同步减小。低频样本较少且与高频共病重叠，两种头下未形成一致的高频相对收益。
- 证据：[test 配对统计](outputs/Step2/test/paired.csv)、[类别距离差值](outputs/Step3/h1_class_distance_deltas.csv)、[类别距离图](outputs/Step3/report/figures/04_class_distances.png)、[配对差图](outputs/Step3/report/figures/05_h1_deltas.png)、[案例](outputs/Step3/report/figures/case_H1.png)。

## H2：共享/私有分支改善跨模态区分度

- 比较组：C−A、D−B；保持负样本采样与提示设置一致。
- 主指标：双向 Recall@5 均值及 mAP。
- 解释指标：共享空间对齐、配对余弦距离、类内/类间距离比、模态间隙、每维标准差与奇异值谱；同时检查私有分支是否保留方差。
- 预期方向：检索改善、共享空间对齐改善且区分度不下降。
- 最终判断：**完整假设证据不足；普通负例条件下的检索子结论支持**。test C−A 的双向 R@5 增加 1.77 个百分点，95% 区间 [+0.63, +2.93]；mAP 约 +0.98，[+0.33, +1.66]。D−B 的 R@5 为 −0.23，[−1.27, +0.87]；mAP 约 −0.14，[−0.76, +0.49]，证据不足。
- 几何解释：C 共享分支相对 A 的均匀性、有效秩与高低频距离比改善，但 Alignment 增加约 0.105。C/D 私有文本的 256 维中平均约 251 维 std<0.001，呈现方差坍缩；解耦收益具有采样条件依赖性。
- 证据：[test 配对统计](outputs/Step2/test/paired.csv)、[共享/私有对照](outputs/Step3/shared_private_comparison.csv)、[谱与方差表](outputs/Step3/report/tables/spectral.csv)、[方差图](outputs/Step3/report/figures/03_private.png)、[案例](outputs/Step3/report/figures/case_H2.png)。

## H3：冻结权重的五版本提示集成改善检索

- 比较组：分别在 R0、A、B、C、D 内比较五版本与原文单版本。
- 主指标：双向 Recall@5 均值；辅助报告 Recall@1/10、mAP、配对距离与逐查询排名。
- 五版本：原文，以及分别添加 Chest X-ray findings:、Radiology findings:、Chest radiograph report:、Imaging observations: 前缀；正文不改。
- 集成方式：逐版本经过对应方法的文本头，L2 归一化、求均值后再次归一化；不更新任何权重。
- 预期方向：五版本检索指标改善。
- 最终判断：**证据不足**。test 上 R0/A/B/C/D 的双向 R@5 配对差值依次为 +0.10/−0.10/−0.03/+0.27/+0.03 个百分点，95% 区间依次为 [0.00,+0.30]/[−0.60,+0.37]/[−0.53,+0.43]/[−0.30,+0.83]/[−0.50,+0.63]，均包含零，mAP 区间也均跨零。
- 几何解释：val 中 A—D 的距离差与排名差 Spearman 相关约 0.632—0.667，R0 为 0.482；提示产生的改善和退化并存。两种差值均定义为五版本减原文，负排名差为改善。
- 证据：[正式 test 配对统计](outputs/Step2/test/paired.csv)、[H3 全部检索差值](outputs/Step3/report/tables/test_h3.csv)、[距离—排名图](outputs/Step3/report/figures/08_h3_distance_rank.png)、[相关统计](outputs/Step3/h3_query_correlation_summary.csv)、[案例](outputs/Step3/report/figures/case_H3.png)。

## 统一统计与交付

val 用于开发、早停及固定集合的几何分析；test 用于最终报告。各方法保持候选库和候选 ID 顺序一致。同检查配对为唯一相关项。

三个训练种子报告均值±样本标准差（ddof=1）；双向结果先按同种子平均方向，再汇总种子。主要方法差值采用患者配对 bootstrap 1000 次，随机种子42，固定候选库，方向及种子先在患者内合并后重采样；95%区间反映查询抽样不确定性。

分步提示筛选的固定预算 Top20 与冲突候选优先实验单列，不与解耦开关混合归因；筛选只使用训练数据。

## 第五组完整交付

- [表征空间量化分析专章（Word）](outputs/Step3/report/representation_analysis.docx) · [Markdown](outputs/Step3/report/representation_analysis.md)
- [完整假设校验文档（Word）](outputs/Step3/report/hypothesis_validation.docx) · [Markdown](outputs/Step3/report/hypothesis_validation.md)
- [主要差值区间图](outputs/Step3/report/figures/10_test_intervals.png) · [完整检索差值表](outputs/Step3/report/tables/test_effects.csv)
- [五病种距离图](outputs/Step3/report/figures/11_disease_distances.png) · [逐维标准差图](outputs/Step3/report/figures/12_dimension_std.png) · [逐维数值](outputs/Step3/report/tables/per_dimension_std.csv)
- [输入路径映射](outputs/Step3/report/inputs.json) · [输入哈希与核对范围](outputs/Step3/report/report_audit.json)

报告及附件位于outputs/Step3/report/。数据路径中metrics/summary/paired为test，query_ranks/top5为val，具体映射见inputs.json。
