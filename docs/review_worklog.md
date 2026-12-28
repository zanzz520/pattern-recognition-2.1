# 第三组 Step 1.4 人工复核工作记录

记录日期：2026-12-02。本次工作完成了 [交接文档](handoff.md) 第 3 节剩下的三项：标注 20 对难负例，汇总假负例比例，更新结论。按 [项目规则](../AGENTS.md)，逐样本判定、报告正文和查询 ID 只保留在被 Git 忽略的 `outputs/` 中，本文只记录方法和汇总统计。

## 1. 开始前的状态

`outputs/Step1/group3/review_20.csv` 有 20 行，`adjudication` 和 `reviewer_note` 两列全部为空，文件最后修改于 2026-11-26。`review_status.json` 的状态为 `awaiting_review`，`pending=20`，`false_negative_fraction=null`。

## 2. 标注方法

判定口径沿用 [实验约定](group3.md)。每一行比较查询报告和被加权负例报告的主要胸片所见，重点看病变的存在或否定、位置和侧别、程度，以及伴随病变。三个判定值的含义如下：

- `near_equivalent`：两份报告的主要所见语义近似。如果只差在装置、手术夹、轻度骨质退变这类不影响胸部诊断的地方，不算实质差异。
- `different`：至少有一项影响匹配的主要所见不一致。例如一份有肺水肿或血管充血，另一份明确没有；或者一份有结节、肺炎、心脏扩大、积液或肺不张，另一份没有。
- `unclear`：报告信息不足，凭文本判断不了。本批样本没有用到这一项。

判定先在 AI 辅助下逐条起草，再由第三组成员逐条核对，于 2026-12-02 确认，没有修改。每行的 `reviewer_note` 用一句中文写明判定理由。

复核表只改了 `adjudication` 和 `reviewer_note` 两列。写回后核对过：`seed`、`direction`、`query_id`、`candidate_id`、`query_report`、`candidate_report` 六列与原表逐格相同，列顺序、UTF-8 BOM 和 Windows 换行（CRLF）也与原文件一致。

## 3. 汇总统计

汇总调用的是 `python mine_negatives.py --mode review` 背后的 `mimic_pipeline.prompt_review.prepare_review`，原有的一致性检查全部通过。这些检查包括配置和缓存指纹、训练集划分、两种策略的候选与加权日志是否相同，以及复核样本是否与重新抽样的结果一致。运行输出为“0 of 20 review items awaiting human adjudication”，`review_status.json` 的状态变为 `complete`。

| 项目 | 数值 |
|---|---:|
| 样本数 | 20 |
| `near_equivalent` | 9 |
| `different` | 11 |
| `unclear` | 0 |
| `pending` | 0 |
| 可判定样本（分母） | 20 |
| 假负例比例 = near / (near + different) | 45% |

| 分层 | 近似等价 / 样本数 |
|---|---:|
| 图搜文（I2T） | 6 / 10 |
| 文搜图（T2I） | 3 / 10 |
| 种子 42 | 4 / 7 |
| 种子 43 | 3 / 7 |
| 种子 44 | 2 / 6 |

判为近似等价的样本，多数是两份都没有急性异常的正常或近正常胸片。判为不同的样本，差异集中在肺水肿或充血、心脏扩大、积液、肺不张、肺结节和肺炎的有无上。45% 只描述按查询分层抽出的这 20 对样本。样本量小，不宜外推到全量加权日志，也不宜在方向或种子之间比较高低。全量日志的标签重合率 10.90% 是另一项代理指标，计算口径不同，所以两者分开报告。

## 4. 文档更新

- `docs/group3_results.md`：在 Step 1.4 段落写入上述计数、比例和分层结果，替换原来的“人工判定还未填写，假负例比例暂缺”。
- `PROJECT.md`：在“重要结论”中补充复核结果，并把“下一步工作”更新为提交和交付。
- `docs/handoff.md` 没有改动，保留为 2026-11-27 的交接快照。

`python scripts/check_repository.py` 的运行结果为 PASS，提交问题数为 0。这次没有改动源码。


