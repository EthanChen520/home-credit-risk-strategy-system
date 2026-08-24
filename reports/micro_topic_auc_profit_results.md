# AUC 与相同通过率利润比较结果

> 课题：《为什么 AUC 更高的信用模型，不一定能带来更高利润？——从信用风险排序、审批阈值到策略收益模拟》

## A. 数据和模型口径

本分析只读取三份已保存的固定验证集预测，不训练或重新拟合模型。Logistic Regression 与 LightGBM 均为 Application-only，可用于算法层比较；Final LightGBM 额外使用 Bureau 和 Installments，不能把其全部指标变化归因于算法。

`total_realized_backtest_profit` 使用验证集历史 TARGET 和模拟经济参数计算；`total_expected_simulated_profit` 使用同一验证集风险十分位经验坏账率。两者都不是金融机构真实财务利润。

## B. 数据一致性校验

- 三份预测均为 61,503 行、61,503 个唯一 `SK_ID_CURR`，`DATA_SPLIT` 仅含 `valid`。
- 三份预测的客户集合和 TARGET 完全一致；没有重复客户。
- 每份预测均与 `application_train` 的 `AMT_CREDIT`、`AMT_ANNUITY` 一对一合并，TARGET 一致。
- 三个模型均满足 AUC > 0.5、坏样本平均分高于好样本、D10 坏账率高于 D1，因此高分方向为高违约风险。
- `BASE_ASSUMPTIONS` 与 `profit_assumptions.csv` 的参数名、值和单位逐项一致。
- Final LightGBM 重算曲线与原 `approval_profit_curve.csv` 对账通过。

完整校验证据见 `outputs/tables/micro_topic_data_validation.csv`。

## C. 三张图的结果

1. 图 1 显示在相同 Application 特征范围下，LightGBM 的 AUC 和 KS 均高于 Logistic。
2. 图 2 显示 Final LightGBM 的模拟历史标签回测利润随通过率变化并非单调；拒绝过少保留较多高风险损失，拒绝过多则损失业务规模。
3. 图 3 在完全相同目标拒绝率下比较三个模型，隔离了阈值网格差异，但 Final LightGBM 仍包含额外特征。

## D. 相同特征范围下的模型比较

- Logistic Regression：AUC 0.751858，KS 0.374572。
- Application-only LightGBM：AUC 0.770292，KS 0.401309。
- LightGBM 相对 Logistic：AUC +0.018434，KS +0.026737。
- Application-only LightGBM 的模拟历史标签回测利润高于 Logistic 的目标拒绝率：5%、10%、15%、20%、25%、30%、35%、40%、45%、50%、60%；低于 Logistic 的目标拒绝率：70%。

## E. 相同通过率下的利润比较

由于三个模型使用相同客户数和相同目标拒绝率，实际通过率和获批数量逐网格一致。各模型模拟历史标签回测利润峰值如下：

| 模型 | AUC | KS | 峰值目标拒绝率 | 峰值通过率 | 峰值利润（亿元模拟货币单位） |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.751858 | 0.374572 | 15% | 85.00% | 24.0081 |
| LightGBM | 0.770292 | 0.401309 | 15% | 85.00% | 24.6475 |
| Final LightGBM | 0.783187 | 0.427268 | 15% | 85.00% | 24.9844 |

- Final LightGBM 相对 Logistic 的利润更高网格：5%、10%、15%、20%、25%、30%、35%、40%、45%、50%、60%、70%；更低网格：无。
- 最明确的同特征范围反例位于 70% 目标拒绝率：Application-only LightGBM 的 AUC 更高，但模拟历史标签回测利润相对 Logistic 为 -3,642,677，差异较小，应视为单一验证集上的教学证据而非稳定因果结论。
- 逐拒绝率的利润、获批坏账率、坏客捕获率和好客误拒率差异见 `outputs/tables/micro_topic_model_profit_differences.csv`。

## F. AUC 与利润关系的解释

AUC 是对所有好坏客户对的全局排序概率，利润则由某个审批阈值附近的局部排序、客户授信金额、历史标签以及利率/LGD/成本假设共同决定。因此：

- AUC 提升不保证每个阈值的客户集合都更赚钱；
- 同一模型也会因阈值不同出现不同利润，且利润峰值通常不是最低风险点；
- 高风险客户的金额分布会影响利润，AUC 本身不使用 `AMT_CREDIT`；
- 模拟参数变化可能改变利润最优点，但不会改变已经计算的 AUC。

## G. 结果是否支持原课题标题

支持，但反例幅度有限。Application-only LightGBM 虽然 AUC 更高，在 70% 目标拒绝率下的模拟历史标签回测利润却比 Logistic 低 3,642,677 模拟货币单位（约 0.0364 亿元模拟货币单位）。

无论是否出现直接反例，图 2 都清楚证明“模型排序更好”与“阈值选择带来的利润最大化”是两个不同问题。标题应被解释为方法论命题，而不是声称 AUC 与利润负相关。

## H. 局限性

1. 策略选择和策略评价使用同一固定验证集，存在策略选择偏差。
2. expected profit 的风险分组坏账率来自同一验证集，存在同样本乐观偏差。
3. `PRED_DEFAULT` 未进行概率校准，主要是风险排序分数，不是正式 PD。
4. 所有利率、LGD 和成本均为模拟假设。
5. Final LightGBM 包含额外 Bureau 和 Installments 特征，不能与 Application-only 模型进行纯算法归因。
6. 结果属于教学性质的离线回测，不代表真实金融机构利润。
7. 不得根据单一验证集结果宣称因果关系或生产环境效果。
8. 利润模型未覆盖期限、提前还款、回收时点、贴现、资本占用、税费和运营容量。

## I. 可用于面试的五条结论

1. 我用同一批 61,503 个固定验证客户、相同拒绝率网格和相同经济假设完成了模型利润的可比后处理。
2. 在相同 Application 特征下，LightGBM 的 AUC/KS 均高于 Logistic，但利润仍必须在具体阈值下计算。
3. AUC 不使用客户金额或成本信息；利润由排序、阈值、金额和经济参数共同决定。
4. Final LightGBM 的增益包含额外 Bureau/Installments 信息，不能全部归因于模型算法。
5. 所有利润结果是验证集历史标签与模拟参数的教学回测，必须同时披露策略选择偏差和同样本 PD 偏差。

## J. 新增文件列表

- `scripts/micro_topic_auc_profit_comparison.py`
- `outputs/tables/micro_topic_model_profit_comparison.csv`
- `outputs/tables/micro_topic_model_profit_differences.csv`
- `outputs/tables/micro_topic_data_validation.csv`
- `outputs/figures/micro_topic_figure_1_model_metrics.png`
- `outputs/figures/micro_topic_figure_2_threshold_profit.png`
- `outputs/figures/micro_topic_figure_3_model_profit_comparison.png`
- `reports/micro_topic_auc_profit_results.md`
