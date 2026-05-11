## 🌍 Air Quality in India: Pollution Trends, City Comparison & AQI Analysis

> Data Visualization & Environmental Insights: Air pollution is one of the most serious environmental health risks worldwide. In this notebook, we explore air quality data across multiple Indian cities, analyzing pollution levels, AQI distribution, and environme
- **来源文件**：`前人方法/aqi-prediction.ipynb`
- **单元格统计**：markdown=27, code=26, raw=0, other=0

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

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- 随机森林
- 分类(AQI_Bucket等)
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
df = pd.read_csv(os.path.join(path, "city_day.csv"))
df.head()
```

- **步骤 2：查看数据与字段**

```python
df = pd.read_csv(os.path.join(path, "city_day.csv"))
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
df['AQI_Bucket'].unique()
```

- **步骤 5：特征工程**

```python
df["Date"] = pd.to_datetime(df["Date"])
df.duplicated().sum()
```

- **步骤 6：划分数据集**

```python
from sklearn.model_selection import train_test_split
# List of numerical features
numerical_features = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene', 'Year', 'Month', 'Day']
# Define target variable
y = df['AQI']
# One-hot encode 'City' and 'Season'
city_encoded = pd.get_dummies(df['City'], prefix='City')
season_encoded = pd.get_dummies(df['Season'], prefix='Season')
# Concatenate numerical features and one-hot encoded features to create X
X = pd.concat([df[numerical_features], city_encoded, season_encoded], axis=1)
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")
```

- **步骤 7：建模(树模型)**

```python
from sklearn.ensemble import RandomForestRegressor
# Initialize a RandomForestRegressor model
rf_model = RandomForestRegressor(random_state=42)
# Train the model
rf_model.fit(X_train, y_train)
print("RandomForestRegressor model trained successfully.")
```

- **步骤 8：评估**

```python
from sklearn.metrics import mean_absolute_error, r2_score
# Make predictions on the test set
y_pred = rf_model.predict(X_test)
# Calculate Mean Absolute Error (MAE)
mae = mean_absolute_error(y_test, y_pred)
# Calculate R-squared (R2) score
r2 = r2_score(y_test, y_pred)
# Print the evaluation metrics
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R-squared (R2) Score: {r2:.2f}")
```

- **步骤 9：保存/导出**

```python
import pickle
# Define a filename for the saved model
model_filename = "random_forest_aqi_model.pkl"
# Save the trained rf_model to the specified file
with open(model_filename, 'wb') as file:
    pickle.dump(rf_model, file)
print(f"RandomForestRegressor model saved successfully to {model_filename}")
```

### 关键输出/现象（从 Notebook 输出中抽取）
- <class 'pandas.core.frame.DataFrame'> RangeIndex: 29531 entries, 0 to 29530 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 29531 non-null object 1 Date 29531 non-null object 2 PM2.5 249
- Mean Absolute Error (MAE): 19.84 R-squared (R2) Score: 0.89

### 文档结构（提取到的 Markdown 标题）
- `## 🌍 Air Quality in India: Pollution Trends, City Comparison & AQI Analysis`
- `## Data overview`
- `## Data loading`
- `## EDA & Data Cleaning`
- `## Feature Engineering`
- `## AQI Distribution Analysis`
- `## Pollution Trend Over Time`
- `## Correlation Between Pollutants`
- `# Task`
- `## Prepare data for modeling`
- `### Subtask:`
- `## Train a regression model`
- `### Subtask:`
- `## Evaluate the model`
- `### Subtask:`
- `# Task`
- `## Save the Trained Model`
- `### Subtask:`
- `## Load the Saved Model`
- `### Subtask:`
- `## Make a Prediction with the Loaded Model`
- `### Subtask:`
- `#### Instructions`
- `## Final Task`
- `### Subtask:`
- `## Summary:`
- `### Data Analysis Key Findings`
- `### Insights or Next Steps`

### 评估/指标（若可从输出中捕捉到）
- Mean Absolute Error (MAE): 19.84 R-squared (R2) Score: 0.89

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。
