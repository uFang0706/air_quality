## ai-project-sem-4
- **来源文件**：`前人方法/ai-project-sem-4.ipynb`
- **单元格统计**：markdown=0, code=32, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`
- `city_hour.csv`
- `station_day.csv`
- `station_hour.csv`
- `stations.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- （无）

### 用到的主要库
- pandas
- numpy
- matplotlib
- seaborn
- sklearn

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- 随机森林
- 分类(AQI_Bucket等)
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
```

- **步骤 2：查看数据与字段**

```python
print("=" * 50)
print("CITY_DAY DATASET")
print("=" * 50)
print("\nFirst few rows:")
print(city_day.head())
print("\nData Info:")
print(city_day.info())
print("\nBasic Statistics:")
print(city_day.describe())
print("\nMissing Values:")
print(city_day.isnull().sum())
```

- **步骤 3：缺失值分析**

```python
print("=" * 50)
print("CITY_DAY DATASET")
print("=" * 50)
print("\nFirst few rows:")
print(city_day.head())
print("\nData Info:")
print(city_day.info())
print("\nBasic Statistics:")
print(city_day.describe())
print("\nMissing Values:")
print(city_day.isnull().sum())
```

- **步骤 4：缺失值处理**

```python
# import all libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
print("Libraries imported successfully!")
```

- **步骤 5：特征工程**

```python
# Convert Date to datetime
df['Date'] = pd.to_datetime(df['Date'])
# Extract time features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['Quarter'] = df['Date'].dt.quarter
# Check unique values in categorical columns
print("Unique Cities:", df['City'].nunique())
print("Unique AQI Buckets:", df['AQI_Bucket'].unique())
print("\nPreprocessing completed!")
print(f"Dataset shape after feature engineering: {df.shape}")
```

- **步骤 6：划分数据集**

```python
# import all libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
print("Libraries imported successfully!")
```

- **步骤 7：标准化/编码**

```python
# import all libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
print("Libraries imported successfully!")
```

- **步骤 8：建模(树模型)**

```python
# import all libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
print("Libraries imported successfully!")
```

- **步骤 9：评估**

```python
# import all libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
print("Libraries imported successfully!")
```

- **步骤 10：保存/导出**

```python
import pickle
# Assuming 'model' is your trained model object (e.g., linear_regression_model)
with open('rfAQI.pkl', 'wb') as file:
    pickle.dump(rf_model, file)
with open('gbAQI.pkl', 'wb') as file:
    pickle.dump(gb_model, file)
with open('lrAQI.pkl', 'wb') as file:
    pickle.dump(lr_model, file)
```

### 关键输出/现象（从 Notebook 输出中抽取）
- ================================================== CITY_DAY DATASET ================================================== First few rows: City Date PM2.5 PM10 NO NO2 NOx NH3 CO SO2 \ 0 Ahmedabad 2015-01-01 NaN NaN 0.92 18.22 17.15 NaN 0.92 27.
- LINEAR REGRESSION RMSE: 59.3957 MAE: 31.0094 R² Score: 0.8073
- RANDOM FOREST REGRESSOR RMSE: 41.0338 MAE: 21.3388 R² Score: 0.9080 Top 10 Feature Importances: Feature Importance 0 PM2.5 0.493998 4 CO 0.396875 1 PM10 0.037881 5 O3 0.015999 2 NO2 0.014373 3 SO2 0.014018 6 Year 0.009511 8 Day 0.007934 7 M
- GRADIENT BOOSTING REGRESSOR RMSE: 43.4564 MAE: 23.6518 R² Score: 0.8969
- ================================================== MODEL COMPARISON ================================================== Model RMSE MAE R² Score 0 Linear Regression 59.395705 31.009352 0.807337 1 Random Forest 41.033815 21.338760 0.908046 2 G

### 文档结构（提取到的 Markdown 标题）
- （无）

### 评估/指标（若可从输出中捕捉到）
- LINEAR REGRESSION RMSE: 59.3957 MAE: 31.0094 R² Score: 0.8073
- RANDOM FOREST REGRESSOR RMSE: 41.0338 MAE: 21.3388 R² Score: 0.9080 Top 10 Feature Importances: Feature Importance 0 PM2.5 0.493998 4 CO 0.396875 1 PM10 0.037881 5 O3 0.015999 2 NO2 0.014373 3 SO2 0.0
- GRADIENT BOOSTING REGRESSOR RMSE: 43.4564 MAE: 23.6518 R² Score: 0.8969
- ================================================== MODEL COMPARISON ================================================== Model RMSE MAE R² Score 0 Linear Regression 59.395705 31.009352 0.807337 1 Random

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。
- 同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。
