## Handling Missing Values in Python

> >Real world data is messy and often contains a lot of missing values. There could be multiple reasons for the missing values but primarily the reason for missingness can be attributed to | Reason for missing Data | |--| |Data doesn't exist | |Data not collecte
- **来源文件**：`前人方法/a-guide-to-handling-missing-values-in-python.ipynb`
- **单元格统计**：markdown=38, code=36, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- `../input/titanic/test.csv`
- `../input/titanic/train.csv`

### 用到的主要库
- pandas
- numpy
- matplotlib
- seaborn
- sklearn
- xgboost
- lightgbm

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- XGBoost
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
train=pd.read_csv('../input/titanic/train.csv')
test=pd.read_csv('../input/titanic/test.csv')
print('Training data shape: ', train.shape)
print('Testing data shape: ', test.shape)
# First few rows of the training dataset
train.head()
```

- **步骤 2：查看数据与字段**

```python
train=pd.read_csv('../input/titanic/train.csv')
test=pd.read_csv('../input/titanic/test.csv')
print('Training data shape: ', train.shape)
print('Testing data shape: ', test.shape)
# First few rows of the training dataset
train.head()
```

- **步骤 3：缺失值分析**

```python
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
from sklearn import preprocessing
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
import missingno as msno
```

- **步骤 4：缺失值处理**

```python
#Drop rows which contains any NaN or missing value for Age column
train_1.dropna(subset=['Age'],how='any',inplace=True)
train_1['Age'].isnull().sum()
```

- **步骤 5：划分数据集**

```python
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
from sklearn import preprocessing
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
import missingno as msno
```

### 关键输出/现象（从 Notebook 输出中抽取）
- （无）

### 文档结构（提取到的 Markdown 标题）
- `# Handling Missing Values in Python`
- `# Objective`
- `# Data`
- `# Loading necessary libraries and datasets`
- `## Reading in the dataset`
- `## Examining the Target column`
- `# Detecting Missing values`
- `## Detecting missing values numerically`
- `## Detecting missing data visually using Missingno library`
- `### Visualizing the locations of the missing data`
- `# Reasons for Missing Values`
- `## Finding reason for missing data using matrix plot`
- `## Finding reason for missing data using a Heatmap`
- `## Finding reason for missing data using Dendrogram`
- `# Treating Missing values`
- `## Deletions`
- `### Pairwise Deletion`
- `### Listwise Deletion/ Dropping rows`
- `### Dropping complete columns`
- `## Imputations Techniques for non Time Series Problems`
- `### Basic Imputation Techniques`
- `## Imputations Techniques for Time Series Problems`
- `### Time Series dataset`
- `### Imputing using ffill`
- `### Imputation using bfill`
- `### Imputation using Linear Interpolation method`
- `## Advanced Imputation Techniques`
- `### K-Nearest Neighbor Imputation`
- `### Multivariate feature imputation - Multivariate imputation by chained equations (MICE)`
- `# Algorithms which handle missing values`

### 评估/指标（若可从输出中捕捉到）
- （无）

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。
