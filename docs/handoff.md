# 第三组交接｜分步提示与测试时增强

交接核对日期为 2026-11-27。**评分、筛选、提示集成和正式测试已完成。接手后的首要任务是给 20 对难负例填写人工判定，再汇总假负例比例并更新实验报告。** 当前 20 对均待标注，已有权重和评估结果可直接复用。

第三组负责两个实验。Step 1.4 比较 B 组的两种训练负例筛选策略。Step 2.2 比较每种模型在冻结权重时使用报告原文和五版本文本集成的检索表现，用于检验 H3。第四组负责汇总检索，第五组负责表征空间分析。 [项目上游交接说明](https://github.com/jiang-yx6/Pattern-Recognition-MedCLIP/blob/main/docs/handoff.md) · [实验约定](group3.md) · [第三组结果](group3_results.md)

## 1. 接手时核对输入和环境

| 用途 | 本地材料 | 版本约定 |
|---|---|---|
| H3 单版本与五版本正式比较 | `configs/default.json`、`outputs/Step0/indices/`、`outputs/Step0/features/`、`outputs/Step1/training/` | 索引、冻结特征和动态训练权重来自第二组 `outputs_backup` 中相互匹配的一套。备份 `Step0` 下旧的训练和检索结果属于历史运行。 |
| Step 1.4 固定预算对照 | `outputs/Step1/group3/budget_evidence/` | 来自原 `Step1_delivery` 的独立配置、特征、候选、权重和加权日志。这里的训练缓存指纹与 H3 主实验不同，运行时保留各自配套的文件。 |
| 源码和入口 | `mimic_pipeline/`、`mine_negatives.py`、`evaluate_retrieval.py` | 本地副本基于第二组交付源码，沿用项目的六个正式入口。GitHub 仓库提供项目规范，当前工作副本里的第三组改动还未提交。 |

从项目根目录运行命令。新机器可按项目约定准备 Python 3.11、PyTorch 2.5.1 和 `requirements-medclip.txt`。已有缓存时，以下命令可在 CPU 上运行。交付中的正式评估实际使用 Python 3.12.14、PyTorch 2.14.0+cpu，环境版本、配置及缓存和权重指纹均写入运行记录。只拿到 GitHub 源码时，还需从组内取得上述配套的 `outputs/`。 [运行说明](../README.md) · [正式评估运行记录](../outputs/Step1/evaluation/test/runtime.json)

## 2. 已完成的步骤与复现方法

### Step 1.4 分步提示和固定预算难负例筛选

1. 为肺不张、心脏扩大、实变、肺水肿和胸腔积液各配置三条短提示，分别描述存在、解剖位置和否定。用冻结 MedCLIP 特征计算三项余弦相似度。取前两项均值减去否定项，乘预训练缩放系数后经 sigmoid 得分。在有效标签中，阳性得分低于 0.2 或阴性得分高于 0.8 时记为冲突。未知和不确定标签按掩码处理。
2. 在 B 组训练集内，先取每个查询的 Top50 有效候选，再比较直接取 Top20 和冲突候选优先、按相似度补满 20 个。固定批次和加权规则，对实际出现在批内的入选负例加权 2。已复用并核对种子 42、43、44 的候选和逐批加权日志，也已完成两套权重的独立测试集评估。
3. 正式消融的置信分数为 **0.49425–0.50999**，冲突数为 **0**。每种策略、每个种子各有 **160,000 条双向候选关系**，候选与实际加权日志一致。两策略的测试集逐查询排名也一致，双向 Recall@5 均为 **9.43% ± 0.83 个百分点**。报告时写明，本轮阈值下规则未改变候选，因此这次实验无法估计实际发生候选替换时的效果。

```powershell
python mine_negatives.py --mode scores
python mine_negatives.py --mode review
python evaluate_retrieval.py --split test --budget-ablation --device cpu
```

`scores` 对主缓存计算短提示分数，`review` 读取原 `Step1_delivery` 的匹配证据并生成正式消融的冲突清单、候选对照和复核统计。原交付的短提示使用固定批次内最长句补齐，主缓存的短提示统一补齐到 77 token。引用正式三种子结果时使用 `group3/fixed_budget_prompt_scoring/`。 [冲突与评分摘要](../outputs/Step1/group3/fixed_budget_prompt_scoring/prompt_diagnostics.json) · [候选与加权记录对照](../outputs/Step1/group3/budget_comparison.csv) · [独立测试集检索](../outputs/Step1/group3/budget_evidence/evaluation/test/budget_retrieval.csv)

### Step 2.2 五版本测试时增强（TTA）

1. 固定五个文本版本。第一版为报告原文，其余四版分别加 `Chest X-ray findings:`、`Radiology findings:`、`Chest radiograph report:`、`Imaging observations:`，正文保持原样。
2. R0 使用冻结特征，A/B/C/D 分别用种子 42、43、44 的权重投影每个版本，C/D 取共享分支。每个版本先做 L2 归一化，求均值后再归一化。对照固定图像特征、模型权重、候选库和排序规则，以同一 `study_id`（检查编号）为唯一正确匹配。
3. 验证集和正式测试集各有 **26 个设置**。正式测试使用 500 个检查，保存图搜文（I2T）和文搜图（T2I）的 Recall@1/5/10、mAP（平均精度均值）、分组查询数和逐查询排名。H3 的主指标为双向 Recall@5，按患者配对 bootstrap（自助重采样）1,000 次计算“五版本减单版本”的 95% 区间。单个前缀的诊断只用验证集。
4. 测试集上五种方法的变化幅度均小于 **0.3 个百分点**，95% 区间均包含零，**H3 的结论为证据不足**。验证集上 D 的下降在测试集未重现。第四组在主表保留两套提示结果，第五组可用验证集同一批检查的配对距离和名次分析变化。

```powershell
python evaluate_retrieval.py --split val --summarize-prompts
python evaluate_retrieval.py --split val --prefix-diagnostics --device cpu
python evaluate_retrieval.py --split test --prompts both --device cpu
```

前两条读取验证集已有产物或在验证集上做逐前缀诊断。第三条会重生成正式测试结果，审阅现成产物时可直接读取表格。11 项自动测试和提交范围检查已有通过记录。需要重新检查时运行 `python -m unittest discover -s tests -v` 和 `python scripts/check_repository.py`。 [H3 主表](../outputs/Step1/evaluation/test/prompt_effects.csv) · [完整测试集指标](../outputs/Step1/evaluation/test/metrics.csv) · [验证集逐前缀诊断](../outputs/Step1/evaluation/val/prefix_diagnostics.csv)

## 3. 还剩什么

1. **阅读并标注 20 对报告。** 复核表中的候选均真实参与过负例加权，覆盖三个种子、20 个不同查询，图搜文和文搜图各 10 对。只填写 `adjudication` 和可选的 `reviewer_note`，保留 UTF-8 CSV 格式、查询 ID 和报告原文。 [人工复核表](../outputs/Step1/group3/review_20.csv)

   | `adjudication` | 判定口径 |
   |---|---|
   | `near_equivalent` | 两份报告的主要胸片所见语义近似，可标为疑似假负例。 |
   | `different` | 病变存在性、否定、位置或侧别、程度、伴随病变等存在会影响匹配的实质差异。 |
   | `unclear` | 报告信息不足，凭文本难以判断。可在 `reviewer_note` 简述原因。 |

2. **汇总人工假负例比例。** 标注后从项目根目录运行 `python mine_negatives.py --mode review`。它保留已填判定并生成 `review_status.json`。交付前确认 `pending=0`，记录三类计数及分母。人工假负例比例为 `near_equivalent / (near_equivalent + different)`，`unclear` 单列。若无可判定样本，报告比例缺失及原因。全量日志中的标签重合率是另一项代理指标，分别报告。 [复核统计状态](../outputs/Step1/group3/review_status.json)
3. **更新结论并交接。** 在 [第三组结果](group3_results.md) 的 Step 1.4 段落补上人工统计，在 [项目状态](../PROJECT.md) 更新复核进度。第四组和第五组可先接收现有评估材料，人工统计完成后再补入总报告。

## 4. 最终交付清单

| 接收方 | 交付内容 | 文件位置 |
|---|---|---|
| 第三组接手人 | 本文档、实验约定、配置、依赖和可运行源码 | `docs/handoff.md`、`docs/group3.md`、`configs/default.json`、`requirements-medclip.txt`、`mine_negatives.py`、`evaluate_retrieval.py`、`mimic_pipeline/`。第三组模块为 `prompt_scoring.py`、`prompt_ensemble.py` 和 `prompt_review.py`。 |
| 总报告负责人 | 冲突清单、固定预算对照、独立测试检索结果、人工复核统计 | `outputs/Step1/group3/` 下的 `fixed_budget_prompt_scoring/`、`budget_comparison.csv`、`budget_evidence/evaluation/test/budget_retrieval.csv` 和 `review_status.json`，以及更新后的 `docs/group3_results.md`。 |
| 第四组 | 测试集总表、H3 分种子及方法汇总、候选顺序与逐查询排名 | `outputs/Step1/evaluation/test/`。总表为 `metrics.csv`，H3 为 `prompt_effects.csv` 和 `prompt_effects_by_seed.csv`，各方法子目录包含 `candidate_order.csv` 和 `query_ranks.csv`。 |
| 第五组 | 验证集单／五版本特征、逐查询配对距离与排名、前缀诊断 | `outputs/Step1/evaluation/val/paired_prompt_queries.csv`、`prefix_diagnostics.csv` 及各方法 `prompts_1/`、`prompts_5/` 下的 `features.npz`。 |

源代码和说明可随项目版本交接。`outputs/` 已由 Git 忽略，含报告正文的复核表、逐样本产物、特征和权重通过组内获授权的渠道交接。汇报使用汇总统计及可共享材料。
