# MIMIC-CXR / MedCLIP 跨模态检索实验

按课程说明书和分工组织实验，共用六个入口及 `configs/default.json`。第一组负责 Step 0，第二组负责 Step 1 训练，第三组负责 Step 1.4 筛选和 Step 2.2 提示集成，第四组负责 Step 2 统一评估，第五组负责 Step 3 表征分析。入口依赖整个 `mimic_pipeline/` 包。

## 第五组 B · 两份文档与配套图表

交付位于授权工作区的 `outputs/Step3/report/`：`representation_analysis.docx` 为分析专章，`hypothesis_validation.docx` 为假设校验，均附 Markdown；`figures/`、`tables/` 和 `case_evidence.json` 为证据附件。不含 PPT、完整实验报告或文献综述。

只读取已有结果生成报告，无需模型权重或 PyTorch。Python 3.11/3.12 环境安装 `requirements-group5-report.txt`，并准备 Noto Sans CJK 中文字体。`inputs.json` 显式映射上传后被放平的 val/test 文件，不能将根目录的 test 指标误作 val 指标。

```bash
python -m pip install -r requirements-group5-report.txt
python -m mimic_pipeline.group5_report
python -m mimic_pipeline.group5_report --render-documents
python -m unittest discover -s tests -p 'test_group5_report.py' -v
```

第一条生成命令仅写入报告子目录，不覆盖 Step3 原始 CSV 或旧几何图；第二条将该目录中的两份 `*.template.md` 与自动生成的数值表合成为 Markdown/Word。本次按用户明确要求，将 `outputs/Step3/report/` 的文档、模板、图表与病例附件一并纳入 Git；不改变其他输出目录的忽略规则，病例材料仍仅限获授权成员使用。可用 `--inputs` 和 `--destination` 显式指定输入映射与报告目录。

## 便携包使用方法

完整解压到短路径后，先读 [第五组交接指南](第五组交接指南.md)。可直接用浏览器打开 [测试报告](outputs/Step2/test/index.html) 和 [验证集 Top5](outputs/Step2/val/top5.html)，无需安装 Python。两个集合各 500 张展示图随包保存，请勿单独移动页面。图片和报告仅限有权访问该数据的成员使用。

运行代码需另备 Python 和依赖。仅复算 Step 2 和 Step 3 时，可用 Python 3.11 创建独立环境并运行 `python -m pip install -r requirements-step23.txt`。包内不带本机运行环境、完整原始数据或 MedCLIP 主干权重，无法直接重建 Step 0。Step 2 和 Step 3 使用已提供的冻结特征和训练权重。

## 第四组 · Step 2 交付

准备 Step 0 索引和缓存、Step 1 的 12 份主实验权重。第四组入口直接重算双向排名，有历史记录时额外校验。先检查验证集，再生成最终测试结果。

```powershell
python evaluate_retrieval.py --group4 --split val
python evaluate_retrieval.py --group4 --split test
```

打开 [测试集双向 Top5](outputs/Step2/test/top5.html)、[验证页](outputs/Step2/val/index.html) 或 [测试报告](outputs/Step2/test/index.html)。每个集合独立保存候选顺序、排名、总表、配对统计、计时、性能图和案例。详见 [第四组交付说明](docs/group4.md)。旧的 Step1/group4/val 仅用于早期调试。含报告正文、逐样本数据和权重的 outputs 目录保留在授权工作区，不纳入源码提交。

## 第三组 · 输入与提示实验

项目规范见 [上游 README](https://github.com/jiang-yx6/Pattern-Recognition-MedCLIP) 和 [实验假设](hypotheses.md)。本地实现基于第二组源码交付，采用仓库约定的 `configs/default.json`、`outputs/Step0`（数据索引、冻结特征）和 `outputs/Step1`（下游权重和结果）。数据缓存和评估权重来自补充包中相互匹配的版本。

### 运行

按上游说明使用 Python 3.11、PyTorch 2.5.1 和 `requirements-medclip.txt`。缓存与模型齐全时，第三组的评估与复核流程可在 CPU 执行。

```powershell
python -m unittest discover -s tests -v
python mine_negatives.py --mode scores
python mine_negatives.py --mode review
python evaluate_retrieval.py --split val --summarize-prompts
python evaluate_retrieval.py --split val --prefix-diagnostics --device cpu
python evaluate_retrieval.py --split test --prompts both --device cpu
python evaluate_retrieval.py --split test --budget-ablation --device cpu
```

两条验证集命令保留已有的检索结果目录。测试评估输出到 `outputs/Step1/evaluation/test`。`docs/group3.md` 记录实验口径、结果位置和标注规则。
