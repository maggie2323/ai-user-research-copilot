# AI User Research Copilot

**周慧子 · Maggie Zhou**　/　产品定义、交互设计、原型开发与 AI 评估

[English](README_EN.md) · [产品实览](docs/walkthrough.md) · [设计记录](docs/field-notes.md) · [评估与原始数据](evaluation/README.md) · [本地运行](#本地运行)

一款面向产品经理和用户研究员的本地反馈分析工作台。把分散的反馈整理成可核对的主题占比，沿着研究发现回到用户原话，再决定下一步验证什么。
## Product Documentation

[Product Requirements Document (PRD)](docs/PRD.md) · [Download PDF](docs/PRD.pdf)

The PRD covers user needs, product scope, functional requirements, AI agent workflows, evaluation criteria, and future iterations.


## 产品实览

![反馈总览，包含反馈量、情感分布和可下钻的主题排行](assets/overview.png)

**退款体验**　演示库里，24 条退款反馈占全部 100 条的 **24%**，占含负面主题的 60 条反馈的 **40%**。这两道问题的分母不同。记录按 ID 去重，24 条退款记录由三种原文重复生成，仅演示统计逻辑。

| 从负面主题下钻到原文 | 核对研究发现引用的反馈 |
|---|---|
| [![下钻](assets/drill.png)](docs/walkthrough.md) | [![引用](assets/evidence.png)](docs/walkthrough.md) |

入口难找、提交后看不到进度、到账时间不明确，分别对应三个不同的产品改动。工作台保留原文和范围，方便团队在评审时拆开讨论。[查看完整流程与演示数据说明 →](docs/walkthrough.md)

## 评估与迭代

### E032 · 检索命中，比较遗漏

订单页体验研究要求比较加载与筛选。Agent 第一轮已取到两条必需证据，随后四次调用都没有新增必需 ID。最终回答分别列出了两个现象，漏掉了等待成本与操作难度的区别。

| 轮次 | 执行工具 | 新增候选 ID | 新增必需 ID |
|---|---:|---:|---:|
| 首轮搜索 | 2 | 6 | 2 |
| 换词搜索 | 3 | 1 | 0 |
| 原文核对 | 1 | 0 | 0 |

**88.135 秒 · 6 次调用 · FAIL**　下一轮我会把「明确比较」单独列为验收项，对照测试提前停止是否会损失证据。尚未验证该策略能缩短多少时间。

[原始轨迹](evaluation/20261206T050557_715345Z/bad_cases.json) · [回放脚本](experiments/trace_replay.py) · [对照实验设计](experiments/README.md)

### V2 开发集基线

| 任务通过 | 引用精确率 | 检索召回率 | P95 耗时 |
|---|---|---|---|
| **36 / 40** | **93.33%** | **100%** | **64.83 秒** |
| 六组任务 | 15 题宏平均 | 15 题宏平均 | 40 题，不含评审 |

单次 V2 开发集运行，生成与评审使用同一模型。以上数据不能推断 V3.1 的线上质量。[四个失败案例及评分方法](evaluation/README.md)

<details>
<summary>展开历史评估看板</summary>

![评估看板](assets/evaluation.png)

</details>

## 产品决策

| 版本 | 约束与选择 | 记录 |
|---|---|---|
| V1 | 让生成的痛点能回查原话，保留原文与记录 ID | [检索原型](app_v1.py) |
| V2 | 将精确查询、单主题研究、分步取证、反馈分析和澄清分开 | [任务路由](docs/product.md) |
| V2.1 | 长尾等待明显，优先加入阶段反馈和待审保护 | [优先级与审核状态](docs/ux.md) |
| V3 | 按范围统计全部记录，独立保存历史与洞察 | [工作区](app_v3.py) |
| V3.1 | 统计交给固定 SQL，模型负责规划和定性综合。未分类时暂缓主题结论 | [统计回归](test_coverage.py) |

**试点设计**　候选北极星指标是每周被用户明确认可的有效研究任务数。重试去重，同时监测事实错误、成本和延迟。尚无线上使用数据。[指标树与试点方案](docs/metrics.md)

## 本地运行

在仓库根目录使用 Python 3.12。以下命令适用于 macOS 和 Linux，演示及历史复算无需 API 密钥。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python import_baseline.py evaluation/20261206T050557_715345Z
python -m uvicorn app_v3:app --host 127.0.0.1 --port 8000
```

打开[本地工作台](http://127.0.0.1:8000)，选择演示工作区，清空筛选，在「AI 研究」依次点击下列示例并开始研究。

- 退款问题占全部反馈的百分之多少？
- 退款问题占负面反馈的比例

运行 `python experiments/trace_replay.py` 可复核 E032。运行 `python verify_baseline.py` 可重算归档指标。[离线检查与历史版本](docs/verification.md)

**完整功能**　执行 `python -m pip install -r requirements.txt`，按 [.env.example](.env.example) 在本机配置 DASHSCOPE_API_KEY。自由提问、分类与深度报告可能把文本发往 DashScope 并产生费用，仅使用获准的脱敏资料。单用户原型无登录鉴权，仅限本机运行。向量检索范围最多 300 条。本次离线测试不覆盖真实模型服务。
