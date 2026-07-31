# Home Credit Legacy Notebook 只读审计报告

审计日期：2026-07-31  
审计范围：`notebooks/legacy/` 下全部 8 个 Notebook，以及根目录 `README.md`、`requirements.txt`、当前数据目录与 Notebook 已保存输出。  
审计方式：静态读取 Notebook JSON、检查保存的代码单元与输出、解析文件路径，并对原始 CSV 的必要键、日期和分母字段做只读核验。未重新训练模型，未安装依赖，未修改报告以外的文件。

## 1. Executive Summary

旧项目包含两条相互独立的建模分支：

1. `03_feature_engineering.ipynb → 04_model_baseline.ipynb`：申请表特征工程后训练 **Random Forest**。它不是 Logistic Regression。
2. `05_bureau_feature_engineering.ipynb + 07_previous_application_features.ipynb + 08_installments_features.ipynb → 06_lightgbm_model.ipynb`：拼接 Bureau、Previous Application、Installments 特征后训练 LightGBM。

`01_data_loading.ipynb` 和 `02_eda.ipynb` 只做读取与探索，不产生下游文件。

总体结论：

- 当前状态**不能从头到尾复现**。所有 Notebook 都硬编码 `../data/...`；从当前 `notebooks/legacy/` 解析会落到不存在的 `notebooks/data/`，而实际原始数据位于 `data/raw/`、现有处理数据位于 `data/processed/`。
- 编号顺序不是执行顺序：`06` 依赖编号在后的 `07` 和 `08`。
- `03` 在训练/验证划分前合并 train 与 Kaggle test，随后做独热编码和中位数填充；验证集和 Kaggle test 都参与了预处理拟合，验证 AUC 存在污染。
- `05` 的可见代码只能给申请表增加 8 个客户级 Bureau 特征，理论输出应为 130 列，但保存输出声称 138 列；`06` 又出现 `_x` 后缀特征。保存结果明显依赖已删除、已编辑或残留的内核状态。
- Logistic Regression 完全未实现。`04` 实际为 Random Forest，保存的验证 AUC 为 `0.7124869445834515`。
- LightGBM 保存的验证 AUC 为 `0.7781419708311976`，但由于上游列数和特征名称无法由当前代码重建，只能确认“Notebook 中存在该计算与保存输出”，不能确认其完整数据血缘和可复现性。
- 8 张指定数据表中实际使用 6 张；`POS_CASH_balance` 和 `credit_card_balance` 未使用。
- 未计算 KS、PR-AUC、Precision、Recall、F1；无交叉验证、无 early stopping、无训练集指标、无可靠 SHAP。
- 根目录 `README.md` 和 `requirements.txt` 均为 0 字节；环境、结果和项目结构没有可执行说明。
- 共识别 **3 个高风险问题、10 个中风险问题**。详细定义见第 12 节。

## 2. Notebook Dependency Map

### 2.1 实际依赖关系

```text
application_train.csv
    ├── 01_data_loading.ipynb                 （只读探索，无输出）
    ├── 02_eda.ipynb                          （只读探索，无输出）
    ├── 03_feature_engineering.ipynb
    │       + application_test.csv
    │       ├── train_processed.csv
    │       └── test_processed.csv
    │               └── 04_model_baseline.ipynb
    │                       └── submission_baseline.csv
    │
    └── 05_bureau_feature_engineering.ipynb
            + application_test.csv
            + bureau.csv
            + bureau_balance.csv
            ├── train_bureau.csv
            └── test_bureau.csv
                    │
previous_application.csv
    └── 07_previous_application_features.ipynb
            └── previous_features.csv
                    │
installments_payments.csv
    └── 08_installments_features.ipynb
            └── installments_features.csv
                    │
                    └── 06_lightgbm_model.ipynb
                            （无模型文件、无验证预测文件、无测试预测文件）
```

因此，LightGBM 分支的正确先后关系应是 `05 → 07 → 08 → 06`，其中 `05`、`07`、`08` 可并行生成三类中间特征；按文件编号直接执行 `01 → ... → 08` 会在 `06` 缺少 `07`、`08` 输出时失败。

### 2.2 每个 Notebook 的用途、输入、输出与复现判断

| Notebook | 用途 | 输入 | 代码声明的输出 | 上游依赖 | 当前复现判断 |
|---|---|---|---|---|---|
| `01_data_loading.ipynb` | 读取申请训练表，查看形状、类别分布、缺失和描述统计 | `../data/application_train.csv` | 无 | 无 | 路径错误；修正路径后逻辑简单 |
| `02_eda.ipynb` | 性别、年龄、TARGET 和缺失值的初步 EDA | `../data/application_train.csv` | 无 | 无 | 路径错误；只有代码单元，无解释性 Markdown |
| `03_feature_engineering.ipynb` | 合并 train/test、独热编码、填充缺失、构造 4 个申请特征 | application train/test | `train_processed.csv`、`test_processed.csv` | 无 | 路径错误；且存在预处理泄漏 |
| `04_model_baseline.ipynb` | 训练 Random Forest、验证 AUC、生成 Kaggle submission | processed train/test、application train 的 TARGET | `../submission/submission_baseline.csv` | `03` | 输入和输出路径均不存在；输出目录也不存在 |
| `05_bureau_feature_engineering.ipynb` | 两级聚合 bureau_balance 和 bureau，合并回申请表 | application train/test、bureau、bureau_balance | `train_bureau.csv`、`test_bureau.csv` | 无 | 路径错误；代码与保存的 138 列输出不一致 |
| `06_lightgbm_model.ipynb` | 合并 Bureau、Previous、Installments 特征，训练 LightGBM，输出验证 AUC 和重要性 | train/test bureau、TARGET、previous_features、installments_features | 无文件输出 | `05`、`07`、`08` | 路径错误；依赖顺序错误；数据血缘不可重建 |
| `07_previous_application_features.ipynb` | 对 previous_application 全字段 one-hot 后按客户做 4 类统计 | previous_application | `previous_features.csv` | 无 | 路径错误；特征过宽且包含 ID、非有限值和哨兵值 |
| `08_installments_features.ipynb` | 构造付款延迟、付款比例、逾期标志并按客户聚合 | installments_payments | `installments_features.csv` | 无 | 路径错误；付款比例存在 `inf` |

当前 `data/processed/` 中只有 `train_fe.csv`、`X_train_processed.csv`、`X_test_processed.csv`、`y_train.csv`。这些文件名均不是 legacy Notebook 所声明的中间文件名，不能充当其直接依赖。

## 3. Data Tables and Outputs

### 3.1 实际使用的数据表

| 数据表 | 是否实际使用 | 使用位置 | 聚合方法与键 | 重复客户风险 |
|---|---:|---|---|---|
| `application_train` | 是 | `01`、`02`、`03`、`04`、`05`、`06` | 不聚合；主键 `SK_ID_CURR` | 实测 307,511 行、307,511 个唯一客户，无重复 |
| `application_test` | 是 | `03`、`05` | 不聚合；主键 `SK_ID_CURR` | 实测 48,744 行、48,744 个唯一客户，无重复 |
| `bureau` | 是 | `05` | 先按 `SK_ID_BUREAU` 合并余额聚合，再按 `SK_ID_CURR` 聚合 | 最终 groupby 后每客户一行，不应扩行 |
| `bureau_balance` | 是 | `05` | `STATUS` one-hot；按 `SK_ID_BUREAU` 聚合月份 min/max/size 和状态均值 | 实测 `(SK_ID_BUREAU, MONTHS_BALANCE)` 无重复；聚合后每 bureau 一行 |
| `previous_application` | 是 | `07`，产物供 `06` 使用 | one-hot 后按 `SK_ID_CURR` 对全部列做 mean/max/min/sum | 聚合后每客户一行，不应扩行 |
| `installments_payments` | 是 | `08`，产物供 `06` 使用 | 按 `SK_ID_CURR` 聚合付款延迟、比例、逾期率和金额合计 | 聚合后每客户一行，不应扩行 |
| `POS_CASH_balance` | 否 | 无 | 无 | 不适用 |
| `credit_card_balance` | 否 | 无 | 无 | 不适用 |

### 3.2 聚合细节

**Bureau Balance → Bureau（`05` 单元格 5–10）**

- `STATUS` 被独热编码。
- 按 `SK_ID_BUREAU` 计算：
  - `MONTHS_BALANCE`: min、max、size；
  - `STATUS_0` 至 `STATUS_5`: mean。
- 但第二级客户聚合没有使用 `MONTHS_BALANCE_*`、`STATUS_0`、`STATUS_4`、`STATUS_5`，这些中间计算被丢弃。

**Bureau → Customer（`05` 单元格 12–15）**

- 键：`SK_ID_CURR`。
- 最终可见代码只生成 8 个特征：
  - `AMT_CREDIT_SUM`: mean、sum；
  - `CREDIT_DAY_OVERDUE`: max、mean；
  - `DAYS_CREDIT`: mean；
  - `STATUS_1_mean`、`STATUS_2_mean`、`STATUS_3_mean`: 再取 mean。

**Previous Application → Customer（`07` 单元格 4–9）**

- 构造 `APP_CREDIT_RATIO = AMT_APPLICATION / AMT_CREDIT`。
- 对所有类别列 `get_dummies`。
- 对除分组键以外的所有列统一做 mean、max、min、sum，保存输出显示 656 个聚合特征。
- 其中包括 `SK_ID_PREV` 的 mean/max/min/sum，缺乏业务意义；同一 dummy 的 mean/max/min/sum 大量冗余。

**Installments → Customer（`08` 单元格 4–10）**

- `PAYMENT_DELAY = DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT`；
- `PAYMENT_RATIO = AMT_PAYMENT / AMT_INSTALMENT`；
- `LATE_PAYMENT = PAYMENT_DELAY > 0`；
- 按 `SK_ID_CURR` 聚合：
  - PAYMENT_DELAY mean/max；
  - PAYMENT_RATIO mean；
  - LATE_PAYMENT mean；
  - AMT_INSTALMENT sum；
  - AMT_PAYMENT sum。
- 保存输出为 339,587 客户、7 列（含键）。

### 3.3 合并后的样本与列数

- 主申请训练/测试客户键均唯一，辅助表均先聚合为每客户一行，再 left join；从设计上不会产生重复客户。
- `05` 保存输出仍为 307,511 行，`06` 保存输出为训练 307,511 行、测试 48,744 行，行数合理。
- 列数不合理：
  - `application_train` 为 122 列。
  - `05` 的可见聚合只增加 8 列，因此应为 130 列，而保存输出为 138 列。
  - `06` 合并后保存输出为训练 800 列、测试 799 列，恰好继承了上述额外 8 列；Feature Importance 中又出现 `BUREAU_DAYS_CREDIT_mean_x` 等 `_x` 后缀。
- 结论：样本数可解释，特征列血缘不可由当前代码完整解释。

## 4. Data Leakage Audit

| 检查项 | 结论与风险等级 | 证据位置 | 建议修复 |
|---|---|---|---|
| 划分前对全量数据拟合 | **存在，高** | `03` 单元格 3–7：train 与 Kaggle test 先 concat，再 one-hot 和 median fill；直到 `04` 单元格 5 才 split | 先划分训练/验证；只在训练折拟合预处理器，再 transform 验证和 test |
| 标准化器在全量数据 fit | **未发现，低** | 所有 Notebook 均未使用 StandardScaler 或其他 scaler | Logistic 基线若新增，必须把 scaler 放入 Pipeline 并只 fit 训练折 |
| 编码器在全量数据 fit | **存在，高** | `03` 单元格 3、5 对 train+test 一起 `get_dummies`；`06` 单元格 12 在 split 前对完整 train `get_dummies` | 使用可持久化的 OneHotEncoder/ColumnTransformer；训练折 fit |
| 缺失值统计来自全量数据 | **存在，高** | `03` 单元格 7：`data.fillna(data.median())`，统计量来自完整 train、验证候选样本和 Kaggle test | 训练折计算 median；验证/test 仅应用 |
| 特征筛选使用验证信息 | **未发现直接证据，低** | 没有前置特征选择；`06` 重要性在训练后计算 | 若后续按重要性筛选，应嵌套在交叉验证训练折内 |
| TARGET 直接或间接进入特征 | **未发现直接进入，低** | `03` 单元格 2 先分离 TARGET；`06` 单元格 11 在训练前 drop TARGET | 用显式 feature schema 和断言持续检查 TARGET/其衍生列 |
| 使用未来信息 | **潜在，中** | `07` 对所有日期字段无选择聚合；原始数据只读核验发现 `DAYS_LAST_DUE_1ST_VERSION` 有 318,256 个正值，其中 93,864 为 365243 哨兵，约 224,392 为真实正计划日期 | 明确申请时点可得性；区分计划信息与事后结果；过滤或解释申请日后的字段 |
| test 参与训练或特征选择 | **参与预处理，中** | `03` train/test concat 后共同确定类别列和 median；未发现 test TARGET 或模型 fit(test) | test 不得参与任何 fit；只调用训练态 transform |
| 聚合可能含申请后信息 | **控制不足，中** | `05`、`07`、`08` 均未写任何 `<= 0` 时间过滤或 point-in-time 断言 | 在聚合前加入事件时间过滤和质量断言，保存 cutoff 规则 |

补充时间核验：

- `bureau.DAYS_CREDIT` 最大值为 0，无正值；
- `bureau_balance.MONTHS_BALANCE` 最大值为 0，无正值；
- `previous_application.DAYS_DECISION` 最大值为 -1，无正值；
- `installments_payments.DAYS_INSTALMENT` 与 `DAYS_ENTRY_PAYMENT` 最大值均为 -1，无正值。

因此，未发现 Bureau 或 Installments 中明确的申请后实际事件；主要问题是代码没有时点保护，且 Previous Application 把计划未来日期和 365243 哨兵直接当连续数值聚合。

## 5. Validation Audit

### 5.1 Random Forest 分支（`04`）

- `train_test_split(test_size=0.2, random_state=42)`。
- 未设置 `stratify=y`。
- 验证集约 20%，未做交叉验证。
- 未设置 `class_weight`，未采样，未做阈值或代价敏感处理。
- Kaggle test 没有被当作带标签验证集，但在 `03` 中参与了编码和中位数拟合。
- train/validation 的处理形式一致，但这是因为二者在 split 前已经被共同处理，不能视为无泄漏的一致性。
- Random Forest 参数只有 `n_estimators=100`、`random_state=42`、`n_jobs=-1`；没有深度、叶节点、最小样本等约束，存在过拟合风险。
- 只有验证 ROC-AUC；没有训练 AUC，因此无法量化过拟合程度。

### 5.2 LightGBM 分支（`06`）

- `train_test_split(test_size=0.2, random_state=42)`。
- 未设置 `stratify=target`。
- 未做交叉验证。
- 未使用 `class_weight`、`scale_pos_weight` 或采样。
- Kaggle test 未参与 `model.fit`，也未作为验证集；但它在 split 前被独立 one-hot，并参与列对齐流程。
- 完整训练表先编码和填 0，再 split；验证集不是通过训练态预处理器转换。
- 参数：`n_estimators=500`、`learning_rate=0.05`、`num_leaves=31`、`random_state=42`、`n_jobs=-1`，其余使用默认值。
- 没有 `eval_set`、early stopping、最佳迭代轮次或训练集/验证集学习曲线。
- 只有验证 ROC-AUC，无法判断 500 棵树是否过拟合；风险为中。

## 6. Feature Engineering Audit

### 6.1 主要特征类型

**原始申请特征**

- `03` 使用 application_train/test 的全部原始预测列，TARGET 被移除。
- `06` 通过 `train_bureau.csv` 使用原始申请特征，再拼接三类辅助表特征。
- `SK_ID_CURR` 在建模前被删除。

**比率和年龄类特征**

- `03`：`AGE`、`EMPLOYED_YEARS`、`CREDIT_INCOME_RATIO`、`ANNUITY_CREDIT_RATIO`。
- `07`：`APP_CREDIT_RATIO`。
- `08`：`PAYMENT_DELAY`、`PAYMENT_RATIO`、`LATE_PAYMENT`。
- `03` 的四个特征只进入 Random Forest 分支，不进入 LightGBM 分支。

**外部信用评分**

- 原始 `EXT_SOURCE_1/2/3` 被保留。
- `06` 的保存 Feature Importance 中，`EXT_SOURCE_3`、`EXT_SOURCE_2`、`EXT_SOURCE_1` 分别位于前列。

**Bureau 聚合**

- 见第 3 节；最终可见代码只有金额、逾期、信用天数和 STATUS 1–3 的 8 个客户级特征。

**Previous Application 聚合**

- 对全字段和 one-hot 后字段做 mean/max/min/sum，共保存显示 656 个特征。

**Installments 聚合**

- 延迟、支付比例、逾期率、应还与实还金额合计，共 6 个客户级特征。

**未使用的其他历史表**

- 没有 POS_CASH 或 credit card 特征。

### 6.2 质量问题

| 问题 | 证据 | 风险 |
|---|---|---|
| 分母为零与 `inf` | 原始数据核验：previous 的 `AMT_CREDIT=0` 有 336,768 行，`APP_CREDIT_RATIO` 产生 1 个 `inf`、336,768 个 NaN；installments 的 `AMT_INSTALMENT=0` 有 290 行，`PAYMENT_RATIO` 产生 243 个 `inf`、2,907 个 NaN | 中 |
| `inf` 未处理 | `06` 单元格 15 只 `fillna(0)`，不替换正负无穷 | 中 |
| 哨兵极端值 | application 的 `DAYS_EMPLOYED=365243`：train 55,374 行、test 9,274 行；`03` 直接转为约 -1000.67 年。Previous 多个日期也含 365243，并被 max/sum 放大 | 中 |
| 缺失处理粗糙 | `03` 全局中位数；`06` 所有缺失统一填 0，没有缺失指示或按含义处理 | 中 |
| 类别高维和内存 | `07` 对 167 万行全量 one-hot 后再做 4 类聚合；`06` 形成 307,511 × 1,201 的 dense DataFrame。没有稀疏 Pipeline | 中 |
| 类别编码不一致 | `06` train/test 分别 get_dummies 后 `align(join="left")`；test 独有类别被静默丢弃，转换器和类别词表未保存 | 中 |
| 重复/高度相关特征 | 同一 dummy 同时做 mean/max/min/sum；很多二元列的 max/min/sum高度冗余 | 中 |
| 无业务含义 ID | `07` 聚合 `SK_ID_PREV_MEAN/MAX/MIN/SUM`；虽删除客户 ID，但保留并聚合上一申请 ID | 中 |
| 列名冲突风险 | `06` 用正则把所有特殊字符替换为 `_`，不检查规范化后的重名；保存结果已有 `_x` 后缀，说明上游存在同名碰撞/重复血缘 | 中 |
| 泄漏特征 | 未发现 TARGET 直接进入；Previous 的未来计划日期和所有字段无筛选聚合存在时点风险 | 中 |

## 7. Logistic Regression Audit

旧项目**没有 Logistic Regression**。

- 没有导入或实例化 `LogisticRegression`。
- `04_model_baseline.ipynb` 导入并训练的是 `RandomForestClassifier`。
- 因此不存在可审计的 Logistic 输入特征、标准化、类别编码、缺失处理、参数或 Logistic AUC。
- 没有 Logistic 的 KS、PR-AUC、Precision、Recall、F1。
- 当前 dense one-hot 和 249 列申请特征可作为重建 Logistic 基线的原始思路，但不能直接复用现有验证结果；需要训练折拟合的 imputer + one-hot + scaler Pipeline，并考虑稀疏矩阵。

结论：Logistic Regression 不适合作为“当前已存在的基线”，因为它根本未实现；旧代码只能提供部分申请特征构造思路。

### 实际基线 Random Forest

- 输入：`03` 生成的 249 列，删除 `SK_ID_CURR` 后为 248 个模型特征。
- 编码：train/test 合并后 `pd.get_dummies`。
- 缺失：train/test 合并后全局 median。
- 参数：100 棵树、`random_state=42`、`n_jobs=-1`。
- 保存输出 AUC：`0.7124869445834515`，位于 `04` 单元格 7。
- 该 AUC 确实来自 `roc_auc_score(y_valid, pred_valid)` 的保存输出，但受 `03` 预处理泄漏、无 stratify、单次切分影响。

## 8. LightGBM Audit

### 8.1 输入与处理

- 输入由 application + Bureau + Previous Application + Installments 组成。
- 保存输出显示合并后 train 307,511 × 800、test 48,744 × 799。
- 删除 `SK_ID_CURR` 与 train 中的 `TARGET`。
- train/test 分别 `pd.get_dummies`，再按 train 列做 left alignment。
- 所有 NaN 填 0；未处理 `inf`。
- 编码后保存输出：train split 246,008 × 1,201，valid 61,503 × 1,201。
- LightGBM 日志显示实际使用 1,161 个特征，训练正类 19,876、负类 226,132。

### 8.2 参数与验证

- `n_estimators=500`
- `learning_rate=0.05`
- `num_leaves=31`
- `random_state=42`
- `n_jobs=-1`
- 没有 early stopping。
- 没有保存 `best_iteration_`。
- 没有 `eval_set` 或训练/验证双侧指标。
- 无法根据现有输出判断明显过拟合，只能判定“过拟合风险未被监控”。

### 8.3 指标与解释

- 保存输出验证 ROC-AUC：`0.7781419708311976`（`06` 单元格 19）。
- 未计算 KS 或 PR-AUC，也未计算 Precision、Recall、F1。
- Feature Importance 实际完成：
  - `model.feature_importances_` 被整理为表格；
  - 保存输出展示 Top 20；
  - 保存了 Top 20 横向条形图。
- 未显式设置 importance type，`LGBMClassifier` 默认通常对应 split 次数；代码没有同时提供 gain、稳定性或交叉验证重要性。
- SHAP 未导入、未计算、未绘图。不存在可靠 SHAP 解释。

### 8.4 AUC 可信边界

该 AUC 的数值输出确实存在，但以下问题使其不能视为可复现的正式结果：

1. `05` 当前代码应产生 130 列，却保存为 138 列；
2. `06` 重要性列出现 `_x`，当前可见上游代码无法解释；
3. 所有依赖中间文件当前均不存在；
4. 执行计数从 49 跳到 78–97，说明 Notebook 曾在长期内核状态中局部重跑；
5. 没有模型文件、数据 manifest、特征清单或验证预测可用于复核。

## 9. README and Result Consistency Check

根目录 `README.md` 为 0 字节，因此不存在可核对的 README 指标、表使用声明或结构说明。`docs/PRD.md` 描述的是升级项目目标，包括 Logistic、LightGBM、KS、PR-AUC 和 SHAP；它不是 legacy 结果证据。

### 9.1 已由代码和保存输出验证

- application_train：307,511 行、122 列；TARGET 正类 24,825、负类 282,686。
- application_test：48,744 行、121 列。
- `03`：合并后 356,255 × 121，one-hot 后 356,255 × 245，保存显示 test_processed 为 48,744 × 249。
- Random Forest 验证 AUC：`0.7124869445834515`。
- Bureau 原表：1,716,428 × 17；bureau_balance：27,299,925 × 3。
- Previous Application：1,670,214 × 37；聚合保存显示 656 个特征。
- Installments：13,605,401 × 8；聚合保存显示 339,587 × 7。
- LightGBM Notebook 保存的验证 AUC 数字：`0.7781419708311976`。
- LightGBM Feature Importance 表和图确实有保存输出。

### 9.2 代码存在但没有足够输出证据

- `03` 的 train_processed 形状：单元格连续写了 `train_processed.shape` 和 `test_processed.shape`，Notebook 只显示最后一个表达式，因此只有 test 形状有直接输出。
- 各 `to_csv` 代码存在，但当前声明路径下没有相应文件。
- `04` 生成 submission 的代码存在，但当前没有 `submission_baseline.csv`。
- `06` 对 test 做了处理，但没有 test 预测或输出代码。
- 没有训练集 AUC、最佳迭代、稳定性或交叉验证结果。

### 9.3 README 声称但代码未验证

- 无。README 为空，不能归因任何声明。

### 9.4 无法确认或被证据反驳

- Logistic Regression AUC：无法确认，代码不存在。
- `05` 的 138 列：与当前代码计算出的 130 列冲突。
- LightGBM 的完整特征血缘和 AUC 可复现性：无法确认。
- KS、PR-AUC、Precision、Recall、F1：未实现。
- SHAP：未完成。
- 保存模型：未完成。
- legacy 中间数据和验证预测是否曾在别处保存：当前项目中无法确认。

## 10. Engineering Quality

| 项目 | 结论 |
|---|---|
| 数据路径 | 全部硬编码相对路径；迁入 `notebooks/legacy/` 后全部失效；未使用配置或项目根定位 |
| 重复代码 | 多个 Notebook 重复导入、读取 application、拆 TARGET、编码和填充，没有共享函数 |
| 变量命名 | `train/test/data/prev/ins/bb` 简短但上下文依赖强；无 schema 或数据契约 |
| 随机种子 | 两个模型和 split 固定 `random_state=42`；探索及特征工程无随机操作 |
| 环境依赖 | `requirements.txt` 为空；Notebook 元数据仅写 Python 3.13.9；无法重建确切 pandas/sklearn/lightgbm 组合 |
| 模型保存 | 未保存 |
| 验证预测保存 | 未保存 |
| 中间数据 | 代码声明保存多份 CSV，但当前声明路径均不存在；现有 `data/processed` 文件名不匹配 |
| 日志 | 主要依赖交互输出；没有结构化日志、运行元数据、数据版本或耗时记录 |
| 运行顺序 | 强依赖内核和中间 CSV；`06` 先于其依赖 `07/08` 编号；执行计数显示局部重跑 |
| Notebook 文档 | 8 个 Notebook 全部只有代码单元，没有 Markdown 说明、假设、输入输出契约或结论 |
| 内存与性能 | 多次 dense one-hot、全表 concat、宽表 CSV、Previous 全字段四重聚合；存在明显内存和 I/O 风险 |
| 可直接复用性 | 不适合直接移植到升级项目；应先建立可测试、无泄漏、配置化的数据管道 |

## 11. Reuse Decision by Notebook

| Notebook | 分类 | 理由 |
|---|---|---|
| `01_data_loading.ipynb` | **修改后复用** | 基础数据概览逻辑正确，但路径失效、无数据质量断言、无说明 |
| `02_eda.ipynb` | **修改后复用** | 年龄、类别和缺失探索有参考价值；内容浅、绘图重复、未形成可复现报告 |
| `03_feature_engineering.ipynb` | **建议重写** | train/test concat、全量 median 和 split 前编码造成泄漏；哨兵值未处理；CSV 宽表耦合 |
| `04_model_baseline.ipynb` | **建议重写** | 名为 baseline 但不是要求的 Logistic；上游泄漏、无 stratify/CV/不平衡处理、输出路径失效 |
| `05_bureau_feature_engineering.ipynb` | **建议重写** | 两级聚合思路可参考，但代码与 138 列输出冲突，部分中间特征被计算后丢弃，数据血缘不可信 |
| `06_lightgbm_model.ipynb` | **建议重写** | 依赖顺序错误、上游状态污染、无 early stopping、无 CV/不平衡处理、无模型/预测保存、AUC 不可复现 |
| `07_previous_application_features.ipynb` | **修改后复用** | 客户级聚合框架有价值，但全字段四重聚合、ID 特征、哨兵值、未来计划日期、`inf` 和冗余特征必须修正 |
| `08_installments_features.ipynb` | **修改后复用** | 延迟、付款比例、逾期率有明确业务意义；需处理零分母/缺失、增加时点过滤与更多稳健统计 |

没有 Notebook 被列为“可以直接复用”。可以直接继承的是少量业务公式和分层聚合思路，而不是完整 Notebook。

## 12. Critical Issues Ranked by Severity

本节按独立问题计数：**高风险 3 个，中风险 10 个**。

### 高风险

| ID | 问题 | 影响 |
|---|---|---|
| H1 | 所有输入/输出路径在当前目录结构下失效，中间文件名又与 `data/processed` 不一致 | 全流程无法从头执行，任何结果都不能按当前项目复现 |
| H2 | `03` 在 split 前用完整 train + Kaggle test 拟合编码和中位数 | Random Forest 验证 AUC 被验证集和 test 的分布信息污染 |
| H3 | `05` 代码应输出 130 列却保存为 138 列，`06` 又出现无法解释的 `_x` 特征 | LightGBM 特征血缘和 AUC 来源不能由当前代码重建 |

### 中风险

| ID | 问题 | 影响 |
|---|---|---|
| M1 | 两个 split 均未 stratify，且只做一次 holdout | 少数类比例与 AUC 方差缺少控制 |
| M2 | 无交叉验证、无 out-of-fold 结果 | 性能稳定性无法判断 |
| M3 | 无 class_weight、scale_pos_weight、采样或代价敏感评估 | 8.07% 正类下的概率与阈值表现未受控 |
| M4 | LightGBM 无 eval_set、early stopping、best iteration 或训练指标 | 500 轮是否过拟合无法判断 |
| M5 | Previous/Installments 比率产生 `inf`，且只 fill NaN | 非有限特征进入模型，数据质量不可控 |
| M6 | 365243 哨兵和异常就业年数未清洗 | 极端值扭曲均值、最大值、总和和树分裂 |
| M7 | 辅助表没有显式 point-in-time 过滤，Previous 聚合计划未来日期 | 申请时点可得性缺乏保证 |
| M8 | 全字段四重聚合、ID 聚合、dense one-hot 导致冗余和内存风险 | 难解释、难维护、易过拟合，运行成本高 |
| M9 | 指标仅 ROC-AUC；缺少 KS、PR-AUC、Precision、Recall、F1 和阈值分析 | 不能支持信用策略与不平衡场景决策 |
| M10 | README/requirements 为空，且不保存模型、验证预测、特征清单和运行元数据 | 环境与结果均无法审计复现 |

### 低风险或未发现

- TARGET 在训练前被显式移除，未发现直接目标泄漏。
- Kaggle test 未作为带标签验证集，也未进入 `model.fit`。
- Bureau 和 Installments 的核心时间字段实测均不晚于当前申请时点。
- application 与各聚合结果的键设计不会自然造成重复客户。
- 模型与 split 均设置了固定随机种子。

## 13. Recommended Next Step

下一步最高优先级不是继续调参，而是先建立一条**最小、无泄漏、可复现的数据与验证骨架**：

1. 固定项目根目录和 `data/raw`、`data/processed`、`outputs` 路径契约，建立输入文件与列 schema 检查。
2. 先划分或建立 Stratified K-Fold，再把缺失填充、类别编码和标准化封装为只在训练折 fit 的 Pipeline。
3. 先重建 application-only Logistic Regression 基线，保存折外预测并输出 ROC-AUC、KS、PR-AUC、Precision、Recall、F1。
4. 逐表加入 Bureau、Previous、Installments；每次聚合都验证键唯一、行数不变、时间 cutoff、哨兵、NaN/inf。
5. 最后重建带 early stopping 的 LightGBM，并保存模型、特征清单、最佳迭代、训练/验证指标、OOF 预测和可复核的重要性/SHAP 产物。

在上述骨架完成前，不应直接复制 legacy 的中间 CSV、AUC 或完整 Notebook 到新项目。
