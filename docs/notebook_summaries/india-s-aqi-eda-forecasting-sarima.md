## A brief analysis of COVID-19's impact on India's AQI and Time Series Forecasting with SARIMA

> The air quality index (AQI) is an index for reporting air quality on a daily basis. A low AQI indicates good air quality and low levels of pollution while a higher AQI suggests increased concentrations of pollutants in the air which is extremely detrimental to
- **来源文件**：`前人方法/india-s-aqi-eda-forecasting-sarima.ipynb`
- **单元格统计**：markdown=26, code=28, raw=0, other=0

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
- statsmodels

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- ARIMA
- SARIMA
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')
# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory
import os
for dirname, _, filenames in os.walk('/kaggle/input/air-quality-data-in-india'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
```

- **步骤 2：查看数据与字段**

```python
#importing day-wise data of cities
cities= pd.read_csv('../input/air-quality-data-in-india/city_day.csv')
#visualizing the top rows of the dataset
cities.head()
```

- **步骤 3：缺失值分析**

```python
import missingno as msno
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
#finding the proportion of missing values in each column
missing=pd.DataFrame(cities.isna().sum()/len(cities))
missing.columns=['Proportion']
print(missing.sort_values(by='Proportion', ascending=False))
#plotting the number of non-null values in each column
msno.bar(cities)
```

- **步骤 4：缺失值处理**

```python
#filling missing values with zero - can also be imputed by mean of the observations
cities.fillna(0,inplace=True)
#extracting year and month for each record
cities['year'] = pd.DatetimeIndex(cities['Date']).year
cities['month'] = pd.DatetimeIndex(cities['Date']).month
#clubbing all particulate matter
cities['PM']=cities['PM2.5'] + cities['PM10']
#clubbing nitrogen oxides
cities['Nitric']=cities['NO'] + cities['NO2']+ cities['NOx']
#clubbing Benzene, toluene and Xylene together
cities['BTX']=cities['Benzene'] + cities['Toluene']+ cities['Xylene']
#grouping pollutant levels in every city by year and month
cities_group_ym=cities.groupby(['City','year','month'])[['PM','Nitric','CO','NH3','O3','SO2','BTX','AQI']].mean()
cities_group_ym=cities_group_ym.reset_index(['City','year','month'])
cities_group_ym.head()
```

- **步骤 5：特征工程**

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')
# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory
import os
for dirname, _, filenames in os.walk('/kaggle/input/air-quality-data-in-india'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
```

- **步骤 6：建模(时间序列)**

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')
# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory
import os
for dirname, _, filenames in os.walk('/kaggle/input/air-quality-data-in-india'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
```

- **步骤 7：评估**

```python
from sklearn.metrics import mean_squared_error
test= cities['India_AQI']['2019-01':'2019-12']
RMSE=np.sqrt(mean_squared_error(forecasts.predicted_mean,test))
print('RMSE = ',RMSE)
y_true=test
y_pred= forecasts.predicted_mean
mape= np.mean(np.abs((y_true - y_pred) / y_true)) * 100
print('MAPE = ', mape)
```

### 关键输出/现象（从 Notebook 输出中抽取）
- <class 'pandas.core.frame.DataFrame'> RangeIndex: 29531 entries, 0 to 29530 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 29531 non-null object 1 Date 29531 non-null object 2 PM2.5 249
- RMSE = 22.7551159490353 MAPE = 11.640057775135464

### 文档结构（提取到的 Markdown 标题）
- `# **A brief analysis of COVID-19's impact on India's AQI and Time Series Forecasting with SARIMA**`
- `### **Visualizing the most polluted cities for each category of pollutants (2017-19)**`
- `## Analysing the impact of COVID-19 induced lockdown on AQI:`
- `## Cities which had underwent the most drastic improvement in Air Quality:`
- `### Cities which showed an increased AQI as compared to 2019 in the lockdown-months:`
- `### Part 2 : Time Series Analysis and Forecasting:`
- `### Augmented Dicky Fuller Test:`

### 评估/指标（若可从输出中捕捉到）
- RMSE = 22.7551159490353 MAPE = 11.640057775135464

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。
