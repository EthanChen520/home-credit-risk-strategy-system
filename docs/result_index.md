# Result Index

所有关键数字应从下表链接的正式工件追溯；利润相关指标均为模拟结果。

| Stage | Artifact | Purpose | Key metrics / contents | Source file | Simulated? | Interview relevance |
|---|---|---|---|---|---|---|
| Project audit | Legacy audit | 识别旧流程问题 | 路径、泄漏与依赖风险 | [report](../reports/01_project_audit.md) | No | 说明重建动机 |
| Data preparation | Quality summary | 输入与划分质量 | 行列数、键唯一、目标分布、非有限/哨兵检查 | [table](../outputs/tables/data_quality_summary.csv) | No | 数据治理 |
| Logistic | Baseline metrics | 线性基准 | AUC 0.751858; PR 0.233198; KS 0.374572 | [comparison](../outputs/tables/model_comparison.csv) | No | 基线选择 |
| Application LightGBM | Model comparison | 非线性基线 | AUC 0.770292; PR 0.260391; KS 0.401309 | [comparison](../outputs/tables/model_comparison.csv) | No | 模型增量 |
| Bureau | Ablation | 验证 Bureau 增量 | 176 features; AUC 0.775871; KS 0.413218 | [table](../outputs/tables/bureau_ablation_comparison.csv) | No | 特征价值 |
| Installments | Ablation | 验证还款行为增量 | 226 features; AUC 0.783187; PR 0.280047; KS 0.427268 | [table](../outputs/tables/installments_ablation_comparison.csv) | No | 最终候选模型 |
| Stability | 3-fold CV | 评估随机折稳定性 | AUC 0.780498 ± 0.000471; fixed-CV +0.002689 | [summary](../outputs/tables/cross_validation_summary.csv) | No | 冻结依据 |
| Stability | Point-in-time review | 核验字段时点 | 需源系统时间戳验证的字段与证据 | [table](../outputs/tables/feature_point_in_time_audit.csv) | No | 泄漏边界 |
| Segmentation | Deciles / grades | 排序转风险层 | D1 0.9104%; D10 29.6911%; D+E capture 78.0866% | [deciles](../outputs/tables/risk_decile_summary.csv), [grades](../outputs/tables/risk_grade_summary.csv) | No | 风险分层 |
| Approval strategies | Strategy comparison | 比较候选阈值 | Balanced: 75.00% approval; 3.94% bad rate; 63.36% capture | [table](../outputs/tables/approval_strategy_comparison.csv) | Backtest | 策略权衡 |
| Profit simulation | Strategy economics | 假设下比较经济性 | 20% rejection max total expected profit; 70% max unit profit/return | [curve](../outputs/tables/approval_profit_curve.csv), [comparison](../outputs/tables/strategy_profit_comparison.csv) | Yes | 规模与收益 |
| Sensitivity | Assumption scenarios | 测试经济假设 | 27 scenarios; Lenient total-profit best in 12 | [table](../outputs/tables/profit_sensitivity_analysis.csv) | Yes | 情景分析 |
