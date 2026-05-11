## 🌫️ India Air Quality Analysis & AQI Forecasting

> Air pollution is one of India's most critical public health challenges. This notebook analyzes 5 years of CPCB air quality data across 26 Indian cities to identify pollution patterns, seasonal trends, and forecast future AQI levels using time series modeling. 
- **来源文件**：`前人方法/india-aqi-forecasting-arima-vs-lstm.ipynb`
- **单元格统计**：markdown=30, code=20, raw=0, other=0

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
- sklearn
- tensorflow/keras
- statsmodels

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- ARIMA
- LSTM
- 神经网络(全连接)
- 分类(AQI_Bucket等)
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
df = pd.read_csv('/kaggle/input/datasets/rohanrao/air-quality-data-in-india/city_day.csv')
df.head()
```

- **步骤 2：查看数据与字段**

```python
df = pd.read_csv('/kaggle/input/datasets/rohanrao/air-quality-data-in-india/city_day.csv')
df.head()
```

- **步骤 3：缺失值分析**

```python
# check null values
df.isnull().sum()
# dropping columns which have >=50% missing values
df.dropna(thresh=len(df)*0.5, axis=1, inplace=True)
'''
two step imputation where:
1st imputation is city-wise median imputation for pollutants
2nd for those cities which doesn't have no data at all for certain pollutants
'''
for col in df.select_dtypes(exclude=['object']).columns:
    if col == 'AQI':
        continue
    df[col] = df.groupby('City')[col].transform(lambda x: x.fillna(x.median()))
    df[col] = df[col].fillna(df[col].median())
# dropping rows where AQI is null
df.dropna(subset=['AQI'], inplace=True)
# Fixing date and extracting month/year
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
# dropping duplicates
df.drop_duplicates(inplace=True)
print('Clean dataset shape:', df.shape)
```

- **步骤 4：缺失值处理**

```python
# check null values
df.isnull().sum()
# dropping columns which have >=50% missing values
df.dropna(thresh=len(df)*0.5, axis=1, inplace=True)
'''
two step imputation where:
1st imputation is city-wise median imputation for pollutants
2nd for those cities which doesn't have no data at all for certain pollutants
'''
for col in df.select_dtypes(exclude=['object']).columns:
    if col == 'AQI':
        continue
    df[col] = df.groupby('City')[col].transform(lambda x: x.fillna(x.median()))
    df[col] = df[col].fillna(df[col].median())
# dropping rows where AQI is null
df.dropna(subset=['AQI'], inplace=True)
# Fixing date and extracting month/year
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
# dropping duplicates
df.drop_duplicates(inplace=True)
print('Clean dataset shape:', df.shape)
```

- **步骤 5：特征工程**

```python
# 3. Range of date
data = df.copy()
data['Date'] = pd.to_datetime(data['Date'])
print('Starting date:', data['Date'].min())
print('Ending date:', data['Date'].max())
```

- **步骤 6：标准化/编码**

```python
!pip install pmdarima
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")
```

- **步骤 7：建模(深度学习)**

```python
!pip install pmdarima
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")
```

- **步骤 8：建模(时间序列)**

```python
!pip install pmdarima
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")
```

- **步骤 9：评估**

```python
!pip install pmdarima
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")
```

### 关键输出/现象（从 Notebook 输出中抽取）
- <class 'pandas.core.frame.DataFrame'> RangeIndex: 29531 entries, 0 to 29530 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 29531 non-null object 1 Date 29531 non-null object 2 PM2.5 249
- Arima MAE: 38.92180081557148 | Arima RMSE: 44.92424604240566
- LSTM MAE: 44.14702423103517 | LSTM RMSE: 56.076422779278204

### 文档结构（提取到的 Markdown 标题）
- `# 🌫️ India Air Quality Analysis & AQI Forecasting`
- `## Problem Statement`
- `## Objectives`
- `## Dataset`
- `## 1. Importing Libraries`
- `## 2. Data Loading`
- `## 3. Data Exploring`
- `### Observations`
- `## 4. Data Cleaning`
- `### Cleaning Decisions`
- `## 5. Feature Engineering`
- `### Feature created:`
- `## 6. EDA`
- `### a. City Analysis`
- `### b. Seasonal Patterns`
- `### c. Pollutant Correlation`
- `### d. Yearly Trend`
- `## 7. Time Series Modeling`
- `### a. Time Series Prep`
- `### b. ARIMA Model`
- `#### Why ARIMA?`
- `### c. LSTM Model`
- `#### Why LSTM?`
- `### d. Model Comparison`
- `### e. Results`
- `## 8. Conclusion`
- `### Analysis Findings`
- `### Modeling Findings`
- `## 9. Real World Implications`

### 评估/指标（若可从输出中捕捉到）
- Arima MAE: 38.92180081557148 | Arima RMSE: 44.92424604240566
- LSTM MAE: 44.14702423103517 | LSTM RMSE: 56.076422779278204

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。
- 同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。
