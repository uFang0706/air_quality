## Forecasting & Classifying India's Rainfall, Air Quality, and Weather

> **Research Questions** 1. Can we accurately forecast daily rainfall and urban AQI across India, and how do SARIMA and LSTM compare? 2. Can a classification model predict the weather condition (sunny, rainy, foggy …) from routine meteorological features? **Data
- **来源文件**：`前人方法/rainfall-aqi-weather-predictive-analytics.ipynb`
- **单元格统计**：markdown=41, code=56, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- `/kaggle/input/datasets/iamraahulm/weatherdataset/IndianWeatherRepository.csv`
- `/kaggle/input/datasets/wydoinn/daily-rainfall-data-india-2009-2024/daily-rainfall-at-state-level.csv`
- `daily-rainfall-at-state-level.csv`
- `IndianWeatherRepository.csv`
- `normal.csv`

### 用到的主要库
- pandas
- numpy
- matplotlib
- seaborn
- sklearn
- statsmodels
- xgboost

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- 随机森林
- XGBoost
- SARIMA
- LSTM
- 分类(AQI_Bucket等)
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
df1 = pd.read_csv('/kaggle/input/datasets/wydoinn/daily-rainfall-data-india-2009-2024/daily-rainfall-at-state-level.csv')
df1['date'] = pd.to_datetime(df1['date'], errors='coerce')
print(f"Shape: {df1.shape}")
print(f"Date range: {df1['date'].min().date()} : {df1['date'].max().date()}")
print(f"\nMissing values (%):")
print((df1.isnull().mean() * 100).round(2).to_string())
df1.head()
```

- **步骤 2：查看数据与字段**

```python
df1 = pd.read_csv('/kaggle/input/datasets/wydoinn/daily-rainfall-data-india-2009-2024/daily-rainfall-at-state-level.csv')
df1['date'] = pd.to_datetime(df1['date'], errors='coerce')
print(f"Shape: {df1.shape}")
print(f"Date range: {df1['date'].min().date()} : {df1['date'].max().date()}")
print(f"\nMissing values (%):")
print((df1.isnull().mean() * 100).round(2).to_string())
df1.head()
```

- **步骤 3：缺失值分析**

```python
df1 = pd.read_csv('/kaggle/input/datasets/wydoinn/daily-rainfall-data-india-2009-2024/daily-rainfall-at-state-level.csv')
df1['date'] = pd.to_datetime(df1['date'], errors='coerce')
print(f"Shape: {df1.shape}")
print(f"Date range: {df1['date'].min().date()} : {df1['date'].max().date()}")
print(f"\nMissing values (%):")
print((df1.isnull().mean() * 100).round(2).to_string())
df1.head()
```

- **步骤 4：缺失值处理**

```python
# Dataset 1
df1_clean = df1.copy()
df1_clean = df1_clean.dropna(subset=['date', 'actual'])
# Cap physically implausible national-mean values
df1_clean['actual'] = df1_clean['actual'].clip(upper=500)
# Drop confirmed-artifact column
df1_clean = df1_clean.drop(columns=['deviation'], errors='ignore')
df1_clean['month'] = df1_clean['date'].dt.month
df1_clean['year']  = df1_clean['date'].dt.year
print(f"Dataset 1 - rows after cleaning: {len(df1_clean):,} (from {len(df1):,})")
```

- **步骤 5：特征工程**

```python
#  Core
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
#  Modelling – forecasting
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
```

- **步骤 6：划分数据集**

```python
#  Core
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
#  Modelling – forecasting
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
```

- **步骤 7：标准化/编码**

```python
#  Core
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
#  Modelling – forecasting
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
```

- **步骤 8：建模(树模型)**

```python
#  Core
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
#  Modelling – forecasting
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
```

- **步骤 9：建模(深度学习)**

```python
# Sequence builder
def make_sequences(values: np.ndarray, lookback: int = 30):
    """Convert a scaled 1-D array into (X, y) tensors via a sliding window."""
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback:i, 0])
        y.append(values[i, 0])
    X = np.array(X, dtype=np.float32).reshape(-1, lookback, 1)
    y = np.array(y, dtype=np.float32).reshape(-1, 1)
    return X, y
# LSTM architecture
class SequenceLSTM(nn.Module):
    """Two-layer stacked LSTM with dropout for univariate time-series."""
    def __init__(self, hidden1: int = 64, hidden2: int = 32, dropout: float = 0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(1, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden2, 1)
    def forward(self, x):
        x, _ = self.lstm1(x)
        x     = self.drop1(x)
        x, _ = self.lstm2(x)
```

- **步骤 10：建模(时间序列)**

```python
#  Core
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
#  Modelling – forecasting
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
```

- **步骤 11：评估**

```python
#  Core
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
#  Modelling – forecasting
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
```

### 关键输出/现象（从 Notebook 输出中抽取）
- [Dataset 1 (state-level)] Selecting SARIMA order … Best SARIMA order: (0, 1, 1) seasonal: (1, 1, 1, 12) AIC: 325.09 Dataset 1 (state-level) (SARIMA test) MAE= 0.817 RMSE= 1.003
- [Dataset 2 (station-level)] Selecting SARIMA order … Best SARIMA order: (1, 1, 1) seasonal: (1, 1, 1, 12) AIC: 284.68 Dataset 2 (station-level) (SARIMA test) MAE= 2.555 RMSE= 2.866
- [Dataset 1 (state-level)] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.007320 Epoch 20/50 Train MSE: 0.006763 Epoch 30/50 Train MSE: 0.006660 Epoch 40/50 Train MSE: 0.006709 Epoch 50/50 Train MSE: 0.006506 Dataset 1 (state-level) (LSTM 
- [Dataset 2 (station-level)] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.009227 Epoch 20/50 Train MSE: 0.008473 Epoch 30/50 Train MSE: 0.008219 Epoch 40/50 Train MSE: 0.008166 Epoch 50/50 Train MSE: 0.008087 Dataset 2 (station-level) (L
- Rainfall Forecast Performance Dataset Model MAE RMSE Dataset 1 (state-level) SARIMA 0.8173 1.0034 Dataset 1 (state-level) LSTM 1.2767 1.8568 Dataset 2 (station-level) SARIMA 2.5555 2.8660 Dataset 2 (station-level) LSTM 1.2165 1.6328
- [National AQI] Selecting SARIMA order … Best SARIMA order: (1, 1, 1) seasonal: (1, 1, 1, 7) AIC: 15630.80 National AQI (SARIMA test) MAE= 35.135 RMSE= 43.104
- Delhi AQI series: 2009 days (2015-01-01 : 2020-07-01) [Delhi AQI] Selecting SARIMA order … Best SARIMA order: (1, 1, 1) seasonal: (1, 1, 1, 7) AIC: 17087.21 Delhi AQI (SARIMA test) MAE= 88.381 RMSE= 116.095
- [National AQI] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.004023 Epoch 20/50 Train MSE: 0.003583 Epoch 30/50 Train MSE: 0.003246 Epoch 40/50 Train MSE: 0.002928 Epoch 50/50 Train MSE: 0.002701 National AQI (LSTM test) MAE= 14.331 RMSE
- [Delhi AQI] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.010273 Epoch 20/50 Train MSE: 0.008435 Epoch 30/50 Train MSE: 0.006974 Epoch 40/50 Train MSE: 0.006403 Epoch 50/50 Train MSE: 0.006062 Delhi AQI (LSTM test) MAE= 34.940 RMSE= 46.1
- AQI Forecast Performance Series Model MAE RMSE National AQI SARIMA 35.1353 43.1044 National AQI LSTM 14.3313 17.3918 Delhi AQI SARIMA 88.3815 116.0948 Delhi AQI LSTM 34.9402 46.1236

### 文档结构（提取到的 Markdown 标题）
- `# Forecasting & Classifying India's Rainfall, Air Quality, and Weather`
- `### A multi-dataset meteorological analysis: SARIMA · LSTM · Random Forest · XGBoost · Gradient Boosting`
- `## 1 · Imports & environment`
- `## 2 · Data loading & quality audit`
- `### 2.1 Dataset 1 - State-level daily rainfall (2009–2024)`
- `### 2.2 Dataset 2 - Station-level weather & rainfall (2015–2025)`
- `### 2.3 Dataset 3 - Indian Weather Repository (snapshot, ~2023)`
- `### 2.4 Dataset 4 - District-wise rainfall normals (climatological reference)`
- `### 2.5 Dataset 5 - City-level daily AQI (2015–2020)`
- `## 3 · Preprocessing & cleaning`
- `## 4 · Rainfall EDA`
- `### 4.1 National daily rainfall - long-run overview`
- `### 4.2 Annual monsoon cycle`
- `### 4.3 State-level rainfall heterogeneity`
- `### 4.4 Rainfall distribution & outlier inspection`
- `### 4.5 Seasonal decomposition & autocorrelation (Rainfall)`
- `## 5 · AQI EDA (expanded)`
- `### 5.1 National AQI overview & seasonal pattern`
- `### 5.2 Pollutant profiles - city-level heatmap`
- `### 5.3 AQI distribution - violin plots by city (top 12)`
- `### 5.4 AQI seasonal decomposition & autocorrelation`
- `### 5.5 Year-over-year AQI trends & pollutant correlations`
- `### 5.6 PM2.5 vs PM10 scatter - seasonal colouring`
- `## 6 · Weather Data EDA - Dataset 3 (Indian Weather Repository)`
- `### 6.1 Overview of the snapshot`
- `### 6.2 Condition group distribution`
- `### 6.3 Temperature distribution - by condition group`
- `### 6.4 Humidity distribution - by condition group`
- `### 6.5 Wind speed vs visibility - scatter by condition`
- `### 6.6 Correlation heatmap - weather features`

### 评估/指标（若可从输出中捕捉到）
- [Dataset 1 (state-level)] Selecting SARIMA order … Best SARIMA order: (0, 1, 1) seasonal: (1, 1, 1, 12) AIC: 325.09 Dataset 1 (state-level) (SARIMA test) MAE= 0.817 RMSE= 1.003
- [Dataset 2 (station-level)] Selecting SARIMA order … Best SARIMA order: (1, 1, 1) seasonal: (1, 1, 1, 12) AIC: 284.68 Dataset 2 (station-level) (SARIMA test) MAE= 2.555 RMSE= 2.866
- [Dataset 1 (state-level)] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.007320 Epoch 20/50 Train MSE: 0.006763 Epoch 30/50 Train MSE: 0.006660 Epoch 40/50 Train MSE: 0.006709 Epoch 50/50 Train MSE:
- [Dataset 2 (station-level)] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.009227 Epoch 20/50 Train MSE: 0.008473 Epoch 30/50 Train MSE: 0.008219 Epoch 40/50 Train MSE: 0.008166 Epoch 50/50 Train MS
- Rainfall Forecast Performance Dataset Model MAE RMSE Dataset 1 (state-level) SARIMA 0.8173 1.0034 Dataset 1 (state-level) LSTM 1.2767 1.8568 Dataset 2 (station-level) SARIMA 2.5555 2.8660 Dataset 2 (s
- [National AQI] Selecting SARIMA order … Best SARIMA order: (1, 1, 1) seasonal: (1, 1, 1, 7) AIC: 15630.80 National AQI (SARIMA test) MAE= 35.135 RMSE= 43.104
- Delhi AQI series: 2009 days (2015-01-01 : 2020-07-01) [Delhi AQI] Selecting SARIMA order … Best SARIMA order: (1, 1, 1) seasonal: (1, 1, 1, 7) AIC: 17087.21 Delhi AQI (SARIMA test) MAE= 88.381 RMSE= 1
- [National AQI] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.004023 Epoch 20/50 Train MSE: 0.003583 Epoch 30/50 Train MSE: 0.003246 Epoch 40/50 Train MSE: 0.002928 Epoch 50/50 Train MSE: 0.002701 N
- [Delhi AQI] Training LSTM on cuda … Epoch 10/50 Train MSE: 0.010273 Epoch 20/50 Train MSE: 0.008435 Epoch 30/50 Train MSE: 0.006974 Epoch 40/50 Train MSE: 0.006403 Epoch 50/50 Train MSE: 0.006062 Delh
- AQI Forecast Performance Series Model MAE RMSE National AQI SARIMA 35.1353 43.1044 National AQI LSTM 14.3313 17.3918 Delhi AQI SARIMA 88.3815 116.0948 Delhi AQI LSTM 34.9402 46.1236
- ======================================================= RANDOM FOREST ======================================================= 5-fold CV weighted F1: 0.9909 ± 0.0008 Test accuracy: 0.9912 Test weighted
- 5-fold CV weighted F1: 0.9915 ± 0.0009 Test accuracy: 0.9918 Test weighted F1: 0.9918 Classification report: precision recall f1-score support Cloudy 0.98 0.98 0.98 3117 Foggy/Hazy 0.98 0.99 0.99 3799

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。
- 同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。
