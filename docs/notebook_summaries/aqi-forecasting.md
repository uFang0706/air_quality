## aqi-forecasting
- **来源文件**：`前人方法/aqi-forecasting.ipynb`
- **单元格统计**：markdown=0, code=20, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- （无）

### 用到的主要库
- pandas
- matplotlib
- plotly
- sklearn
- tensorflow/keras

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- 神经网络(全连接)
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
import pandas as pd
data = pd.read_csv("/kaggle/input/city_day.csv")
data.head()
```

- **步骤 2：查看数据与字段**

```python
import pandas as pd
data = pd.read_csv("/kaggle/input/city_day.csv")
data.head()
```

- **步骤 3：缺失值分析**

```python
data.isnull().sum()
```

- **步骤 4：缺失值处理**

```python
data.dropna(axis=0, inplace=True)
```

- **步骤 5：特征工程**

```python
import pandas as pd
import plotly.express as px
import plotly.io as pio
# Fix the renderer for Kaggle
pio.renderers.default = "iframe"
# Ensure date format is correct
data['Date'] = pd.to_datetime(data['Date'])
# Graph 1: Line Chart
fig1 = px.line(data, x='Date', y='AQI', color='City', title='AQI Trend Over Time')
fig1.show()
```

- **步骤 6：划分数据集**

```python
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

- **步骤 7：标准化/编码**

```python
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

- **步骤 8：建模(深度学习)**

```python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')
```

- **步骤 9：评估**

```python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')
```

- **步骤 10：保存/导出**

```python
model.save('/kaggle/working/model.h5')
```

### 关键输出/现象（从 Notebook 输出中抽取）
- Listing all files in /kaggle/input: /kaggle/input/stations.csv /kaggle/input/station_hour.csv /kaggle/input/city_day.csv /kaggle/input/city_hour.csv /kaggle/input/station_day.csv
- <class 'pandas.core.frame.DataFrame'> RangeIndex: 29531 entries, 0 to 29530 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 29531 non-null object 1 Date 29531 non-null object 2 PM2.5 249
- <class 'pandas.core.frame.DataFrame'> Index: 6236 entries, 2123 to 29529 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 6236 non-null object 1 Date 6236 non-null object 2 PM2.5 6236 non
- Epoch 1/150 125/125 ━━━━━━━━━━━━━━━━━━━━ 1s 4ms/step - loss: 27379.9570 - val_loss: 18513.8926 Epoch 2/150 125/125 ━━━━━━━━━━━━━━━━━━━━ 0s 3ms/step - loss: 12395.6055 - val_loss: 4577.4849 Epoch 3/150 125/125 ━━━━━━━━━━━━━━━━━━━━ 0s 3ms/ste
- 39/39 ━━━━━━━━━━━━━━━━━━━━ 0s 2ms/step - loss: 513.6794 Mean Squared Error on Test Data: 458.6163330078125

### 文档结构（提取到的 Markdown 标题）
- （无）

### 评估/指标（若可从输出中捕捉到）
- 39/39 ━━━━━━━━━━━━━━━━━━━━ 0s 2ms/step - loss: 513.6794 Mean Squared Error on Test Data: 458.6163330078125

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。
