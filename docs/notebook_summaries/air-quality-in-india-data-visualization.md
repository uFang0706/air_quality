## 🌍 Air Quality in India: Pollution Trends, City Comparison & AQI Analysis

> Air pollution is one of the most serious environmental health risks worldwide. In this notebook, we explore **air quality data across multiple Indian cities**, analyzing pollution levels, AQI distribution, and environmental trends. Through **data cleaning, fea
- **来源文件**：`前人方法/air-quality-in-india-data-visualization.ipynb`
- **单元格统计**：markdown=21, code=29, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- （无）

### 用到的主要库
- pandas
- numpy
- matplotlib
- seaborn

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- 分类(AQI_Bucket等)
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
df = pd.read_csv("/kaggle/input/datasets/rohanrao/air-quality-data-in-india/city_day.csv")
df.head()
```

- **步骤 2：查看数据与字段**

```python
df = pd.read_csv("/kaggle/input/datasets/rohanrao/air-quality-data-in-india/city_day.csv")
df.head()
```

- **步骤 3：缺失值分析**

```python
df.isnull().sum()
```

- **步骤 4：缺失值处理**

```python
cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene','AQI']
df[cols] = df[cols].fillna(df[cols].mean().round(2))
```

- **步骤 5：特征工程**

```python
df["Date"] = pd.to_datetime(df["Date"])
```

### 关键输出/现象（从 Notebook 输出中抽取）
- <class 'pandas.core.frame.DataFrame'> RangeIndex: 29531 entries, 0 to 29530 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 29531 non-null object 1 Date 29531 non-null object 2 PM2.5 249

### 文档结构（提取到的 Markdown 标题）
- `# 🌍 Air Quality in India: Pollution Trends, City Comparison & AQI Analysis`
- `### Data Visualization & Environmental Insights`
- `# 📚 Table of Contents`
- `# 1. Introduction`
- `# 2. Dataset Overview`
- `# 3. EDA &Data Cleaning`
- `# 4) Feature Engineering`
- `# 5) AQI Distribution Analysis`
- `# 6) Most Polluted Cities`
- `# 7) Pollution Trend Over Time`
- `# 8. Correlation Between Pollutants`
- `# 9)AQI Category Analysis`
- `# 10) Weekday vs Weekend`
- `# 11) Conclusion`
- `# References`

### 评估/指标（若可从输出中捕捉到）
- （无）

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。
