# Home Credit Credit Risk Strategy Decision System

> 信用风险建模、风险分层、审批策略与收益模拟

一个面向求职展示的、可复现的信用风险分析工作流：将违约排序模型延伸到数据质量控制、多源客户级特征、稳定性验证、风险分层、候选审批策略和离线收益模拟。它用于说明分析与决策方法，并不构成生产审批系统或真实经营结论。

## Business Problem

违约预测本身不足以回答“应批准多少客户、愿意承担多少风险、规模与收益如何权衡”。本项目先训练客户违约风险排序模型，再用验证集回测风险层级和候选审批规则，最后在明确标注的经济假设下比较规模、风险和单位经济性。

## Project Highlights

- 基于 307,511 名申请客户建立固定、分层的训练/验证划分，并将特征处理拟合限制在训练数据。
- 对比 Logistic Regression 基线和 LightGBM；最终固定验证集的候选模型 ROC-AUC 为 **0.783187**、PR-AUC 为 **0.280047**、KS 为 **0.427268**。
- 引入 51 个 Bureau 特征和 50 个 Installments 特征，最终特征范围为 Application + Bureau + Installments（226 个模型输入特征）。
- 三折分层交叉验证 ROC-AUC 为 **0.780498 ± 0.000471**，支持“**Freeze with documented limitations**”的第一版模型冻结结论。
- 验证集风险十等分的实际坏账率从 D1 的 **0.9104%** 单调上升至 D10 的 **29.6911%**；D+E 两个高风险等级捕获 **78.0866%** 的坏客户。
- 候选 Balanced 策略约批准 75.0% 客户，批准客群坏账率约 3.94%，捕获约 63.36% 坏客户；它是回测候选方案，不是实际最优审批线。

> 所有货币金额、利润和经济参数均为**离线模拟假设**，不代表 Home Credit 的官方经营数据或真实利润。

## End-to-End Workflow

```text
Raw Data
  → Data Audit & Fixed Split
  → Logistic Baseline
  → Application-only LightGBM
  → Bureau Features
  → Installments Features
  → Stability Validation
  → Risk Segmentation
  → Candidate Approval Strategies
  → Offline Profit Simulation
```

## Data Sources and Scope

实际使用的数据表：

- `application_train`：申请时点属性与 `TARGET`。
- `bureau`、`bureau_balance`：历史征信账户及月度状态，按 `SK_ID_CURR` 聚合。
- `installments_payments`：历史还款行为，按客户聚合并构造近期窗口特征。

第一版未纳入 `previous_application`、`POS_CASH_balance` 和 `credit_card_balance`。这是为控制冗余、开发复杂度和项目投入产出而作出的范围冻结，并不表示这些表没有业务价值。

## Modeling Results

| Model | Feature scope | ROC-AUC | PR-AUC | KS |
|---|---|---:|---:|---:|
| Logistic Regression | Application | 0.751858 | 0.233198 | 0.374572 |
| LightGBM | Application | 0.770292 | 0.260391 | 0.401309 |
| LightGBM | Application + Bureau | 0.775871 | 0.270322 | 0.413218 |
| LightGBM (candidate) | Application + Bureau + Installments | **0.783187** | **0.280047** | **0.427268** |

来源：[模型比较](outputs/tables/model_comparison.csv)、[Bureau 消融](outputs/tables/bureau_ablation_comparison.csv)、[Installments 消融](outputs/tables/installments_ablation_comparison.csv)。

## Stability Validation

使用完整训练样本进行 `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`；每折的类别词表与预处理仅由该折训练部分拟合，并使用 early stopping。

| Fold | ROC-AUC | PR-AUC | KS | Best iteration |
|---:|---:|---:|---:|---:|
| 1 | 0.780291 | 0.273646 | 0.422456 | 526 |
| 2 | 0.781037 | 0.268483 | 0.424443 | 610 |
| 3 | 0.780166 | 0.270238 | 0.424314 | 678 |
| Mean ± std | 0.780498 ± 0.000471 | 0.270789 ± 0.002626 | 0.423738 ± 0.001112 | 604.67 ± 76.14 |

固定验证集 ROC-AUC 比 CV 均值高 0.002689，幅度有限但略显乐观；因此当前结论为 **Freeze with documented limitations**。详见[稳定性审查](reports/model_stability_audit.md)。

## Feature Engineering

- **Application**：收入/授信比率、安全除法构造的比值、就业日期异常标记、外部信用评分等。
- **Bureau / Bureau Balance**：账户数量、在贷/结清占比、余额与授信比、逾期历史及月度状态汇总。
- **Installments**：付款延迟、7/30/60/90 DPD、少还款、提前还款率和最近 3/6/12 条还款行为。

所有辅助表均在客户层级聚合，建模表保持每个 `SK_ID_CURR` 一行。对零分母、`NaN`、无穷值和 `DAYS_EMPLOYED=365243` 哨兵值均有显式处理与审查。字段时间审查没有发现实现中明确的泄漏，但公开静态数据缺少生产系统的 as-of 时间戳，来源系统可用时点仍需进一步验证。

## Risk Segmentation

验证集预测按风险由低到高分为 D1–D10，并映射为五个等容量风险等级 A–E。十等分实际坏账率严格单调（Spearman = 1.0000）。

| Segment | Actual bad rate | Interpretation |
|---|---:|---|
| D1 | 0.9104% | 最低风险十等分 |
| D10 | 29.6911% | 最高风险十等分 |
| D + E | — | 捕获 78.0866% 的坏客户 |

来源：[十等分汇总](outputs/tables/risk_decile_summary.csv)、[风险等级汇总](outputs/tables/risk_grade_summary.csv)。

## Candidate Approval Strategies

| Strategy | Approval rate | Approved bad rate | Bad capture rate | Good rejection rate |
|---|---:|---:|---:|---:|
| No Rejection | 100.00% | 8.07% | 0.00% | 0.00% |
| Lenient | 85.00% | 4.95% | 47.90% | 12.11% |
| Balanced | 75.00% | 3.94% | 63.36% | 21.63% |
| Strict | 55.00% | 2.67% | 81.79% | 41.77% |

Balanced 是规模与风险之间的候选折中点；严格策略降低批准客群坏账率，但以更高的好客户误拒和更低规模为代价。来源：[审批策略比较](outputs/tables/approval_strategy_comparison.csv)。

## Offline Profit Simulation

收益计算使用十等分经验坏账率构造 `SEGMENT_PD`，并在利率、资金成本、获客成本、催收成本、LGD、EAD 和违约收入实现率等**模拟假设**下比较策略。

- 基础情景下，约 **20% 拒绝率**对应最高模拟总预期利润（约 2.50B）；它不应被理解为真实最优审批线。
- 约 **70% 拒绝率**对应最高模拟单客预期利润和授信收益率，体现规模、风险与单位经济性之间的权衡。
- 27 组敏感性情景中，Lenient 在 12 组中模拟总利润最高；Strict 在全部 27 组中模拟授信收益率最高。

来源：[利润假设](outputs/tables/profit_assumptions.csv)、[策略利润比较](outputs/tables/strategy_profit_comparison.csv)、[敏感性分析](outputs/tables/profit_sensitivity_analysis.csv)。

## Project Structure

```text
home-credit-risk-strategy-system/
├── data/                 # raw（本地）与 processed（可再生成）数据
├── notebooks/            # 02–09 的可复现分析流程；legacy/ 仅供审计参考
├── src/
│   ├── data/             # 数据质量验证
│   ├── features/         # Application、Bureau、Installments 特征
│   ├── models/           # 评估、LightGBM、稳定性逻辑
│   └── strategy/         # 分层、审批和利润模拟逻辑
├── outputs/
│   ├── tables/           # 指标与策略结果
│   ├── figures/          # 结果图表
│   ├── models/           # 本地模型工件与 schema
│   └── predictions/      # 验证集预测
├── reports/              # 审计、稳定性、策略、利润与最终报告
└── docs/                 # 方法、结果索引、面试材料和数据摘要
```

## How to Run

1. 使用 Python 3.10+ 创建虚拟环境，并执行 `pip install -r requirements.txt`。
2. 将 Kaggle Home Credit 原始 CSV 放在 `data/raw/`，至少包含 `application_train.csv`、`bureau.csv`、`bureau_balance.csv`、`installments_payments.csv`。
3. 按顺序运行：

   `02_data_preparation` → `03_logistic_regression` → `04_lightgbm_model` → `05_bureau_feature_engineering` → `06_installments_feature_engineering` → `07_model_stability_audit` → `08_risk_segmentation_and_approval_strategy` → `09_profit_simulation`

原始 CSV、压缩数据、运行缓存、日志和本地 `.joblib` 模型不纳入 Git；模型可由对应 Notebook 重建。小型结果 CSV、PNG、schema JSON、Notebook 和 Markdown 文档保留，以便检查已报告结果。

## Leakage and Reproducibility Controls

- 固定客户级 train/valid 索引，采用分层划分。
- 填充、编码和类别词表只在训练部分拟合；验证集只做 transform。
- `TARGET` 与 `SK_ID_CURR` 不进入模型特征。
- 外部表先聚合为每客户一行，再合并到申请表。
- 使用安全除法并检查缺失值、无穷值、哨兵值和唯一键。
- 持久化模型与 schema，并对最终候选模型实施三折交叉验证。

## Limitations

- 数据为静态公开数据集，缺少生产系统 as-of 时间戳；部分 Bureau 和 Installments 字段的真实可用时点需要源系统验证。
- 使用 class weighting 后，平均预测分数显著高于实际坏账率；当前分数未做概率校准，不能直接视为 calibrated PD。
- 风险等级、审批策略和利润结果均为验证集回测或离线模拟，不是线上策略验证。
- 未进行拒绝推断、公平性、监管合规、资本占用、运营容量或生产部署评估。

## Resume Summary

- Built a reproducible Home Credit risk analytics workflow covering data quality controls, customer-level feature engineering, LightGBM ranking, and 3-fold stability validation.
- Improved fixed-holdout ROC-AUC from 0.751858 (Logistic Regression) to 0.783187 with Application, Bureau, and Installments features; documented calibration and point-in-time limitations.
- Translated validation predictions into risk grades, candidate approval trade-offs, and offline profit simulations under explicit assumptions.

更多指标和来源见[结果索引](docs/result_index.md)、[方法说明](docs/project_methodology.md)、[最终项目报告](reports/final_project_report.md)与[面试指南](docs/interview_guide.md)。
