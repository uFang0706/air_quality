## Indian Meterology Accuracy
- **来源文件**：`前人方法/dataset-integration-analysis.ipynb`
- **单元格统计**：markdown=5, code=19, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`
- `city_hour.csv`
- `station_day.csv`
- `station_hour.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- `/kaggle/input/daily-rainfall-data-india-2009-2024/daily-rainfall-at-state-level.csv`
- `/kaggle/input/weatherdataset/IndianWeatherRepository.csv`
- `normal.csv`

### 用到的主要库
- pandas
- numpy

### 主要方法/模型（自动识别）
- 缺失值处理

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
df1 = pd.read_csv('/kaggle/input/daily-rainfall-data-india-2009-2024/daily-rainfall-at-state-level.csv')
df1.head()
```

- **步骤 2：查看数据与字段**

```python
df1 = pd.read_csv('/kaggle/input/daily-rainfall-data-india-2009-2024/daily-rainfall-at-state-level.csv')
df1.head()
```

- **步骤 3：缺失值分析**

```python
df1_states = df1['state_name']
df1_states_freq = df1_states.value_counts()
print("No. of states represented:", len(df1_states_freq))
if (len(df1_states_freq) == 28 + 8):
    print("All states and union territories of India are represented.")
else:
    print("NOT all states and union territories of India are represented.")
    print("Missing states or union territories:", 28+8-len(df1_states_freq))
print()
print(df1_states_freq)
```

### 关键输出/现象（从 Notebook 输出中抽取）
- （无）

### 文档结构（提取到的 Markdown 标题）
- `# Indian Meterology Accuracy`
- `## Dataset 1: daily-rainfall-data-india-2009-2024`
- `# Indian Meterology Accuracy`
- `## Dataset 2: indian-rainfall-and-weather-data`
- `## Dataset 3: rainfall-in-india`
- `# Air Quality Index`
- `## Dataset 4: air-quality-data-in-india`
- `# Weather Prediction`
- `## Dataset 5: weatherdataset`

### 评估/指标（若可从输出中捕捉到）
- 该 Notebook 计算了常见评估指标（见代码中相关函数/打印）。

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
