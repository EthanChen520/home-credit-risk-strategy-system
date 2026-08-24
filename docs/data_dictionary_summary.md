# Data Dictionary Summary

这是业务域级摘要，不替代原始 CSV 的完整字段字典。

| Domain | Data source | Aggregation level | Typical features / outputs | Business meaning | Missing treatment | Point-in-time limitation |
|---|---|---|---|---|---|---|
| Application | `application_train` | One row per applicant | income/credit ratios, employment anomaly, external scores | 申请属性与申请时风险信号 | 原始缺失保留给模型/清洗逻辑；安全比率产生缺失 | 公开静态数据未提供生产采集时间 |
| Bureau | `bureau` | Aggregated to `SK_ID_CURR` | account counts, active/closed ratios, debt-to-credit, overdue history | 外部历史授信与账户状态 | 聚合后无记录客户保留缺失 | `DAYS_CREDIT_UPDATE`、结束日期等需 as-of 验证 |
| Bureau Balance | `bureau_balance` joined to Bureau | Account then customer | monthly status, delinquency summaries | 征信账户月度状态 | 无账户/状态客户可为空 | `MONTHS_BALANCE` 相对时间不等同生产可得时间 |
| Installments | `installments_payments` | Consolidated schedule key then `SK_ID_CURR` | delay, shortfall, 7/30/60/90 DPD, recent 3/6/12 windows | 历史还款行为 | 无历史客户保留缺失；安全除法避免 inf | 实际支付信息是否在申请前可见需时间戳验证 |
| Model outputs | Validation predictions / metrics | Customer-level validation output | score, ROC-AUC, PR-AUC, KS, log loss, Brier | 风险排序评估 | 不适用 | 加权分数未校准，不可直接当 PD |
| Strategy outputs | Decile, grade, approval tables | Validation-backtest segment | bad rate, approval, capture, good rejection | 候选规则下的风险权衡 | 不适用 | 仅验证集回测，不是线上表现 |
| Profit outputs | Profit tables | Strategy / scenario | expected profit, ECL, return, sensitivity | 显式假设下的经济性比较 | 不适用 | 所有经济参数均为模拟假设 |

完整派生字段可见 [Bureau 特征字典](../outputs/tables/bureau_feature_dictionary.csv) 与 [Installments 特征字典](../outputs/tables/installments_feature_dictionary.csv)。
