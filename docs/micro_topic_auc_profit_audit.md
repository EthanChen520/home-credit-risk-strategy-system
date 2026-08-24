# 《为什么 AUC 更高的信用模型，不一定能带来更高利润？》只读审计

审计日期：2026-08-07  
审计范围：现有代码、已执行 Notebook、固定验证集预测、策略表、利润表和正式报告。  
审计方式：只读；未训练模型、未重算结果、未修改现有模型/特征/策略/输出。

## A. 已确认的事实

### A.1 模型指标必须区分两种 LightGBM 口径

| 模型 | 特征范围 | 验证样本数 | ROC-AUC | KS | 直接比较含义 |
|---|---|---:|---:|---:|---|
| Logistic Regression | Application-only | 61,503 | 0.751858 | 0.374572 | 线性基线 |
| LightGBM | Application-only | 61,503 | 0.770292 | 0.401309 | 与 Logistic 同特征范围的直接模型比较 |
| 最终 LightGBM | Application + Bureau + Installments | 61,503 | 0.783187 | 0.427268 | 后续分层、策略与利润模拟实际使用的模型 |

因此，若课题讨论“仅改变模型算法”，应使用前两行；若讨论“当前最终模型如何进入策略模拟”，应使用第三行。不能把 0.751858 到 0.783187 的全部提升解释成 LightGBM 算法提升，因为其中还包含 Bureau 和 Installments 特征增量。

指标来源：`outputs/tables/model_comparison.csv`、`outputs/tables/installments_ablation_comparison.csv`。

### A.2 指标是否在完全相同的测试集上计算

是，但项目中的准确名称是**固定验证集**，不是 Kaggle `application_test`：

- `data/processed/valid_index.csv`、Logistic、Application-only LightGBM、最终 LightGBM 预测均为 61,503 行、61,503 个唯一客户、4,965 个坏样本。
- 本次按 `SK_ID_CURR + TARGET` 实际比对：Application-only LightGBM 与 Logistic 不一致 0 行；最终 LightGBM 与 Logistic 不一致 0 行。
- 三份预测均标记 `DATA_SPLIT=valid`，客户顺序也一致；策略客户表与最终 LightGBM 的分数逐客户不一致 0 行。
- Notebook 代码均读取相同的 `train_index.csv` 和 `valid_index.csv`，并检查 train/valid 无交集及 TARGET 一致性。

所以可公平比较各模型的排序指标；但最终 LightGBM 的特征范围更宽。

### A.3 已保存的数据

| 需要的数据 | 是否保存 | 文件与关键字段 |
|---|---|---|
| 验证集真实标签 | 是 | `data/processed/valid_index.csv`；各预测文件也含 `TARGET` |
| Logistic 预测概率/分数 | 是 | `outputs/predictions/logistic_valid_predictions.csv` 的 `PRED_DEFAULT` |
| Application-only LightGBM 预测概率/分数 | 是 | `outputs/predictions/lightgbm_valid_predictions.csv` |
| 最终 LightGBM 预测概率/分数 | 是 | `outputs/predictions/lightgbm_application_bureau_installments_valid_predictions.csv` |
| 客户风险十分位 | 是 | `outputs/tables/approval_strategy_customer_results.csv` 的 `risk_decile` |
| A–E 风险等级 | 是 | 同上文件的 `risk_grade` |
| 客户级审批决策 | 是 | 同上文件的 `lenient_decision`、`balanced_decision`、`strict_decision` |
| 策略汇总 | 是 | `outputs/tables/approval_strategy_comparison.csv` |
| 客户级利润构件 | 是 | `outputs/tables/customer_level_profit_simulation.csv` |
| 阈值—利润曲线 | 是 | `outputs/tables/approval_profit_curve.csv` |
| 策略利润汇总 | 是 | `outputs/tables/strategy_profit_comparison.csv` |

注意：这些 `PRED_DEFAULT` 使用 class weighting 后未做概率校准，应称为违约风险分数或未校准预测分数，不能直接解释为正式 PD。

### A.4 风险十分位计算方法与方向

代码位于 `src/strategy/segmentation.py` 的 `assign_risk_segments`：

1. 按 `PRED_DEFAULT` 升序排列，`SK_ID_CURR` 升序作为确定性并列分数处理。
2. 不使用 `TARGET` 形成边界。
3. 按排序位置等频切成 10 组；每组约 6,150/6,151 人。
4. `D1` 是最低风险，`D10` 是最高风险；数字越高，风险越高。

方向证据：D1 分数范围 0.008982–0.110924、实际坏账率 0.9104%；D10 分数范围 0.702395–0.971802、实际坏账率 29.6911%。因此没有发现概率方向颠倒。

### A.5 A–E 风险等级映射

映射完全由十分位决定：

| 风险等级 | 风险十分位 | 含义 |
|---|---|---|
| A | D1–D2 | 最低风险约 20% |
| B | D3–D4 | 较低风险约 20% |
| C | D5–D6 | 中等风险约 20% |
| D | D7–D8 | 较高风险约 20% |
| E | D9–D10 | 最高风险约 20% |

代码常量为 `GRADE_MAP = {1:'A', 2:'A', ..., 9:'E', 10:'E'}`。映射不使用 TARGET。

### A.6 当前利润比较能力

- **同一模型不同阈值：可以直接比较。** `approval_profit_curve.csv` 已保存最终 LightGBM 在 0%、5%、10%、15%、20%、25%、30%、35%、40%、45%、50%、60%、70% 目标拒绝率下的通过率、风险和利润。
- **不同模型相同通过率：目前不能直接比较。** 三个模型的客户级预测均已保存，但只有最终 LightGBM 被分层并进入利润模拟；缺少按同一拒绝率网格计算的 Logistic/Application-only LightGBM 利润曲线。

## B. 当前可直接使用的数据

建议课题的三张图采用如下口径：

| 图 | 当前状态 | 可直接使用的数据 |
|---|---|---|
| 图 1：模型 ROC-AUC/KS 对比 | 可直接制作 | `model_comparison.csv`；若加入最终模型，再补读 `installments_ablation_comparison.csv` 并明确特征范围不同 |
| 图 2：最终 LightGBM 的通过率/拒绝率—利润曲线 | 可直接制作 | `approval_profit_curve.csv`，同时含 realized backtest 与 expected simulation |
| 图 3：不同模型在相同通过率下的利润 | 尚无汇总表 | 三份预测已具备，但需一次轻量统一计算 |

还可直接使用：

- `risk_decile_summary.csv`：十分位分数区间、实际坏账率、坏客户占比和累计捕获。
- `risk_grade_summary.csv`：A–E 等级汇总。
- `approval_cutoff_analysis.csv`：13 个候选拒绝率下的风险策略指标。
- `approval_strategy_customer_results.csv`：最终 LightGBM 每个客户的分层和三套决策。
- `strategy_profit_comparison.csv`：四套命名策略的利润汇总。
- `profit_assumptions.csv`：全部经济参数及 “Simulated assumption” 标记。

## C. 仍需补充的数据

为严谨回答“AUC 更高是否带来更高利润”，最少缺少一张统一的**模型 × 固定通过率**结果表，建议字段：

```text
model
feature_scope
approval_rate
rejection_rate
roc_auc
ks
approved_count
approved_bad_rate
bad_capture_rate
good_rejection_rate
total_realized_backtest_profit
total_expected_simulated_profit
```

应覆盖至少：

- Application-only Logistic Regression；
- Application-only LightGBM；
- 可选：Application + Bureau + Installments LightGBM（加入时必须提示特征范围不同）；
- 完全相同的固定验证客户和拒绝率网格；
- 完全相同的经济参数、客户授信金额和利润公式。

无需补充模型训练或预测；缺口只是对现有预测做统一排序、审批和利润聚合。

如果课题要做更严格的“预期利润”结论，还缺少独立的策略评估样本或交叉拟合的 decile PD。目前 `SEGMENT_PD` 是在同一固定验证集上按 TARGET 估计并在该验证集上评价，存在乐观偏差。

## D. 策略规则与利润公式

### D.1 候选阈值与审批方向

客户按最终 LightGBM `PRED_DEFAULT` 从高到低排列，拒绝最高风险的前 N 名。高分代表高风险。目标拒绝率通过四舍五入到客户数实现，`SK_ID_CURR` 为并列分数的确定性次级排序。

`score_cutoff` 是最后一个被拒客户的分数；由于并列分数还使用客户 ID 决定顺序，不能脱离该 tie-breaker 简化成纯粹的 `score >= cutoff` 规则。

### D.2 三套策略选择规则

| 策略 | 代码中的选择规则 | 最终选择 |
|---|---|---|
| Lenient / 宽松 | 在实际通过率 ≥85% 的候选中最大化坏客户捕获率；并列时优先更高通过率 | 目标拒绝 15%，实际通过 85.0007% |
| Balanced / 均衡 | 在实际通过率 70%–85% 内最大化 `bad_capture_rate - good_rejection_rate`；并列时优先更高通过率 | 目标拒绝 25%，实际通过 74.9996% |
| Strict / 严格 | 在实际通过率 50%–70% 内最小化获批客户坏账率；并列时优先更高通过率、再更高坏客捕获 | 目标拒绝 45%，实际通过 55.0006% |

“No Rejection” 是全部通过的比较基线。

### D.3 策略结果

| 策略 | 通过率 | 拒绝率（实际） | 获批客户坏账率 | 捕获坏客户比例 | 模拟 realized backtest profit | 模拟 expected profit |
|---|---:|---:|---:|---:|---:|---:|
| No Rejection | 100.0000% | 0.0000% | 8.0728% | 0.0000% | 2,040,218,525（20.40 亿元） | 2,057,388,561（20.57 亿元） |
| Lenient | 85.0007% | 14.9993% | 4.9485% | 47.8953% | 2,498,443,364（24.98 亿元） | 2,481,538,392（24.82 亿元） |
| Balanced | 74.9996% | 25.0004% | 3.9435% | 63.3635% | 2,455,923,102（24.56 亿元） | 2,448,371,020（24.48 亿元） |
| Strict | 55.0006% | 44.9994% | 2.6724% | 81.7925% | 2,055,533,191（20.56 亿元） | 2,049,808,659（20.50 亿元） |

题目中的 **20.40 亿元、24.98 亿元、24.56 亿元**分别是 No Rejection、Lenient、Balanced 的 `total_realized_profit` 四舍五入结果；它们不是 `total_expected_profit`。这里的 “realized” 只是将历史 TARGET 代入模拟经济公式的验证集回测，不是真实财务利润。

### D.4 利润参数

| 参数 | 基础值 | 说明 |
|---|---:|---|
| Annual interest yield | 18% | 对 `AMT_CREDIT` 计算毛利息 |
| Funding cost rate | 6% | 对 `AMT_CREDIT` 计算资金成本 |
| Operating cost | 500/获批客户 | 固定模拟成本 |
| Acquisition cost | 300/获批客户 | 固定模拟成本 |
| Collection cost | 1,000/违约客户 | 违约催收模拟成本 |
| LGD | 70% | 违约损失率 |
| EAD factor | 100% | `EAD = AMT_CREDIT × 1.0` |
| Default revenue realization factor | 25% | 违约客户只实现正常利息的 25% |

全部参数均在 `profit_assumptions.csv` 标记为 `Simulated assumption`，不是 Home Credit 经营参数。

### D.5 客户级完整公式

对客户 i：

```text
EAD_i = AMT_CREDIT_i × EAD_FACTOR
GROSS_INTEREST_i = AMT_CREDIT_i × INTEREST_YIELD
FUNDING_COST_i = AMT_CREDIT_i × FUNDING_COST_RATE
FIXED_COST_i = OPERATING_COST + ACQUISITION_COST

REALIZED_INTEREST_i
  = GROSS_INTEREST_i × [1 - TARGET_i × (1 - DEFAULT_REVENUE_FACTOR)]

EXPECTED_INTEREST_i
  = GROSS_INTEREST_i × [1 - SEGMENT_PD_i × (1 - DEFAULT_REVENUE_FACTOR)]

REALIZED_CREDIT_LOSS_i = TARGET_i × EAD_i × LGD
EXPECTED_CREDIT_LOSS_i = SEGMENT_PD_i × EAD_i × LGD

REALIZED_COLLECTION_COST_i = TARGET_i × COLLECTION_COST
EXPECTED_COLLECTION_COST_i = SEGMENT_PD_i × COLLECTION_COST

REALIZED_PROFIT_IF_APPROVED_i
  = REALIZED_INTEREST_i
  - FUNDING_COST_i
  - FIXED_COST_i
  - REALIZED_CREDIT_LOSS_i
  - REALIZED_COLLECTION_COST_i

EXPECTED_PROFIT_IF_APPROVED_i
  = EXPECTED_INTEREST_i
  - FUNDING_COST_i
  - FIXED_COST_i
  - EXPECTED_CREDIT_LOSS_i
  - EXPECTED_COLLECTION_COST_i
```

拒绝客户的利润贡献设为 0；策略总利润为所有获批客户利润之和。`SEGMENT_PD` 是最终 LightGBM 每个风险十分位在同一验证集上的经验坏账率，不是校准后的客户级 PD。`AMT_ANNUITY` 虽参与输入合并核验，但未进入当前利润公式。

## E. 潜在错误或不一致

### E.1 未发现的错误

- **没有使用训练集展示策略结果。** 分层、审批和利润使用 61,503 行固定验证集预测。
- **没有发现不同模型使用不同样本。** 三份预测的客户与 TARGET 完全一致。
- **没有发现概率方向颠倒。** 高分、较高十分位和较高实际坏账率方向一致。
- **没有发现明确的模型预处理泄漏。** 当前流程固定 split，TARGET/ID 被排除，类别词表与清洗状态在训练部分拟合。
- **报告没有把利润明确写成真实经营利润。** `profit_simulation_report.md` 和参数表均反复标注 simulated / offline validation backtest。

### E.2 需要披露的风险与不一致

| 问题 | 等级 | 审计判断 |
|---|---|---|
| “LightGBM 指标”口径混用 | 中 | Application-only AUC 0.770292 与最终 AUC 0.783187 都存在；课题必须说明特征范围。只有最终模型进入策略利润流程。 |
| `realized_profit` 名称可能被误读 | 中 | 它是历史 TARGET 加模拟经济公式得到的回测值，不是账务实现利润；图中建议写成 “simulated realized-label backtest profit”。 |
| `SEGMENT_PD` 同样本估计与评价 | 中 | 十分位经验坏账率来自固定验证集 TARGET，又用于同一批客户的 expected profit，存在策略层的 in-sample 乐观偏差。 |
| 策略也在同一验证集选择和评价 | 中 | Lenient/Balanced/Strict 根据验证集坏客捕获、误拒和坏账率选择，再在同一验证集报告结果；这是策略选择偏差，不是训练特征泄漏。 |
| 通过率边界的离散取整效应 | 低 | 30% 目标拒绝对应实际通过率 69.99984%，因略低于 70% 被排除于 Balanced；50% 目标拒绝对应 49.99919%，被排除于 Strict。当前命名与代码规则一致，但边界结果受单个客户取整影响。 |
| cutoff 不是完全独立的阈值规则 | 低 | 并列分数使用 `SK_ID_CURR` 决定拒绝顺序，仅记录 score cutoff 无法完全复现边界客户。当前最终分数无并列行，但规则仍应保留。 |
| 风险等级汇总文本编码 | 低 | `risk_grade_summary.csv` 的 `included_deciles` 分隔符显示为乱码（如 `D1鈥揇2`）；客户级 A–E 映射和数值未受影响。 |
| 利润单位不够业务化 | 低 | CSV 使用未命名的 “currency” 数值；20.40 亿元是将 2,040,218,525 除以 1 亿后的展示换算。应在图中写“模拟货币单位”。 |
| 利润公式简化 | 中 | 未建模期限、提前还款、回收时间、贴现、税、资本成本和运营容量；同一 18% 年收益直接作用于不同贷款金额。适合教学情景，不适合真实定价。 |
| 特征时点仍需证明 | 中 | 静态数据中相关相对日期均为非正、实现未发现明确未来记录，但 Bureau 快照与 Installments 实际付款字段缺少生产 as-of timestamp 证明。 |

### E.3 时点字段

根据 `feature_point_in_time_audit.csv` 和稳定性报告，以下信息仍需源系统时间戳证明：

- Bureau extract snapshot、`DAYS_CREDIT`、`DAYS_CREDIT_UPDATE`、`DAYS_ENDDATE_FACT`、`DAYS_CREDIT_ENDDATE`；
- `bureau_balance.MONTHS_BALANCE`；
- Installments 的 `DAYS_INSTALMENT`、`DAYS_ENTRY_PAYMENT` 以及由其构造的延迟、DPD、少还款和最近 3/6/12 条窗口。

当前代码把正的 `DAYS_CREDIT_UPDATE` 转为缺失，静态数据中的 `DAYS_ENDDATE_FACT`、`MONTHS_BALANCE`、`DAYS_INSTALMENT`、`DAYS_ENTRY_PAYMENT` 无正值；这降低但不能消除真实生产时点风险。

## F. 制作三张图所需的最小下一步

### 图 1：模型 AUC 与 KS

无需补跑模型。直接读取：

- `outputs/tables/model_comparison.csv`：同 Application 特征下 Logistic vs LightGBM；
- 若展示最终模型，再读取 `outputs/tables/installments_ablation_comparison.csv` 并在图例标明特征范围。

### 图 2：同一最终 LightGBM 在不同阈值下的利润

无需补跑。直接读取 `outputs/tables/approval_profit_curve.csv`，建议：

- 横轴使用实际通过率或目标拒绝率；
- 分开画 `total_realized_profit` 与 `total_expected_profit`；
- 图注写明二者均基于模拟经济参数，前者只是 observed-label backtest；
- 标注 expected total profit 在 20% 目标拒绝率达到当前网格最大值。

### 图 3：不同模型在相同通过率下的利润

需要一次轻量计算，但不需要训练或重构。最少步骤：

1. 读取三份已保存预测，并再次断言 `SK_ID_CURR`、`TARGET`、行数一致。
2. 从 `application_train.csv` 只读取 `SK_ID_CURR`、`TARGET`、`AMT_CREDIT`、`AMT_ANNUITY`，按固定验证客户一对一合并。
3. 对每个模型复用 `assign_risk_segments`、`simulate_approval_cutoffs` 和相同拒绝率网格。
4. 复用 `build_strategy_customer_results`、`build_customer_profit_table`、`build_approval_profit_curve` 和同一 `BASE_ASSUMPTIONS`。
5. 给每条利润曲线增加 `model`、`feature_scope` 字段后纵向合并；只比较完全相同的实际获批客户数/目标拒绝率。
6. 优先展示 `total_realized_profit` 作为同标签回测，并将 `total_expected_profit` 明确标注为基于各模型同样本 decile PD 的探索性结果。

这项计算只涉及约 61,503 × 3 条客户记录的排序和聚合，属于轻量后处理。若要避免 expected profit 的同样本偏差，应另做 OOF/独立策略评估，这不属于“三张图的最小补充”。

## G. 涉及代码和数据文件的具体路径

### 固定样本与预测

- `data/processed/train_index.csv`
- `data/processed/valid_index.csv`
- `outputs/predictions/logistic_valid_predictions.csv`
- `outputs/predictions/lightgbm_valid_predictions.csv`
- `outputs/predictions/lightgbm_application_bureau_installments_valid_predictions.csv`

### 模型指标

- `outputs/tables/logistic_metrics.csv`
- `outputs/tables/lightgbm_metrics.csv`
- `outputs/tables/model_comparison.csv`
- `outputs/tables/installments_ablation_comparison.csv`

### 分层与审批

- `src/strategy/segmentation.py`
- `src/strategy/approval.py`
- `notebooks/08_risk_segmentation_and_approval_strategy.ipynb`
- `outputs/tables/risk_decile_summary.csv`
- `outputs/tables/risk_grade_summary.csv`
- `outputs/tables/approval_cutoff_analysis.csv`
- `outputs/tables/approval_strategy_comparison.csv`
- `outputs/tables/approval_strategy_customer_results.csv`
- `reports/risk_strategy_report.md`

### 利润模拟

- `src/strategy/profit.py`
- `notebooks/09_profit_simulation.ipynb`
- `outputs/tables/profit_assumptions.csv`
- `outputs/tables/customer_level_profit_simulation.csv`
- `outputs/tables/approval_profit_curve.csv`
- `outputs/tables/strategy_profit_comparison.csv`
- `outputs/tables/profit_sensitivity_analysis.csv`
- `reports/profit_simulation_report.md`

### 模型与时点审查

- `notebooks/03_logistic_regression.ipynb`
- `notebooks/04_lightgbm_model.ipynb`
- `notebooks/06_installments_feature_engineering.ipynb`
- `notebooks/07_model_stability_audit.ipynb`
- `src/models/lightgbm_model.py`
- `src/models/stability.py`
- `src/features/bureau.py`
- `src/features/installments.py`
- `outputs/tables/feature_point_in_time_audit.csv`
- `reports/model_stability_audit.md`

## 审计结论

现有项目已经可以可靠展示“排序指标”和“最终模型在不同审批阈值下的模拟利润并不单调一致”。但它**尚不能直接证明 AUC 更高的模型在相同通过率下利润更高或更低**，因为 Logistic 和 Application-only LightGBM 尚未走同一利润聚合流程。完成该比较只需要复用已保存验证预测做轻量后处理；在生成结论时，还应把模型 AUC、特征范围、realized-label backtest、expected simulation 和真实利润严格区分。
