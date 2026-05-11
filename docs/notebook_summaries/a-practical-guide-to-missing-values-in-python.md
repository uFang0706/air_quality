## 1. Preface

>   
- **来源文件**：`前人方法/a-practical-guide-to-missing-values-in-python.ipynb`
- **单元格统计**：markdown=26, code=32, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- `/kaggle/input/water-potability/water_potability.csv`

### 用到的主要库
- pandas
- matplotlib
- seaborn
- plotly
- sklearn

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
import pandas as pd
import warnings
warnings.simplefilter(action="ignore")
data = pd.read_csv("/kaggle/input/water-potability/water_potability.csv")
data
```

- **步骤 2：查看数据与字段**

```python
data[data['Potability']==0].describe()
```

- **步骤 3：缺失值分析**

```python
df1.isna().sum()
```

- **步骤 4：缺失值处理**

```python
df4 = data.copy()
df4['ph'].fillna(value=data['ph'].median(),inplace=True)
df4['Sulfate'].fillna(value=data['Sulfate'].median(),inplace=True)
df4['Trihalomethanes'].fillna(value=data['Trihalomethanes'].median(),inplace=True)
df4
```

- **步骤 5：特征工程**

```python
import matplotlib.pyplot as plt
import seaborn as sns
data_nulls = (df1.apply(lambda x: x.isnull().value_counts()).T[True]/len(df1)*100).reset_index(name='count')
fig = plt.figure(figsize=(12,6))
fig = sns.barplot(data_nulls, x="index", y="count")
fig.set_title('Null Values in the Data', fontsize=30)
fig.set_xlabel('features', fontsize=12)
fig.set_xticklabels(fig.get_xticklabels(), rotation=45)
fig.set_ylabel('% of null values', fontsize=12)
fig.bar_label(fig.containers[0], fmt='%.1f')
plt.tight_layout()
```

### 关键输出/现象（从 Notebook 输出中抽取）
- （无）

### 文档结构（提取到的 Markdown 标题）
- `# **1. Preface**`
- `# 2. Data`
- `# 3. Missing Value`
- `# 4. Deletions:`
- `# 4.1. Remove Rows`
- `# 4.2. Remove Feature`
- `# 5. IMPUTATION:`
- `# 5.1. GENERAL:`
- `# 5.1.1. Non Time Series:`
- `# 5.1.2. Time Series:`
- `## 5.2. Advanced Imputation Techniques`
- `# 6. Summary`
- `# 7. References`

### 评估/指标（若可从输出中捕捉到）
- （无）

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
