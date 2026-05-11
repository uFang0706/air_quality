## An analysis of the COVID-19's Lockdown effect on the Pollution level in India

> *The air around India Gate in Delhi, before and after Lockdown* *Source: https://www.theguardian.com/environment/2020/apr/11/positively-alpine-disbelief-air-pollution-falls-lockdown-coronavirus* On March 25 2020, the Indian government placed its population of 
- **来源文件**：`前人方法/breathe-india-covid-19-effect-on-pollution.ipynb`
- **单元格统计**：markdown=34, code=44, raw=0, other=0

### 使用的数据（按“本项目/外部”拆分）
- **本项目 `datasets/`**
- `city_day.csv`
- `city_hour.csv`
- `station_day.csv`
- `station_hour.csv`
- `stations.csv`

- **Notebook 中出现但不在本项目内的外部数据**
- `Database.csv`

### 用到的主要库
- pandas
- numpy
- matplotlib
- seaborn
- plotly

### 主要方法/模型（自动识别）
- 缺失值处理
- EDA/可视化
- 分类(AQI_Bucket等)
- 回归(AQI数值)

### 可复现流程（强化版：按步骤 + 关键代码片段）

- **步骤 1：读取数据**

```python
city_day = pd.read_csv('../input/air-quality-data-in-india/city_day.csv')
#city_hour = pd.read_csv('../input/air-quality-data-in-india/city_hour.csv')
#station = pd.read_csv('../input/air-quality-data-in-india/stations.csv')
#station_day = pd.read_csv('../input/air-quality-data-in-india/station_day.csv')
#station_hour = pd.read_csv('../input/air-quality-data-in-india/station_hour.csv')
cities_db = pd.read_csv('../input/indian-cities-database/Indian Cities Database.csv')
```

- **步骤 2：查看数据与字段**

```python
display("CITY DAILY DATA")
display(city_day.head(5))
```

- **步骤 3：缺失值分析**

```python
# Missing values
def missing_values_table(df):
        # Total missing values
        mis_val = df.isnull().sum()
        # Percentage of missing values
        mis_val_percent = 100 * df.isnull().sum() / len(df)
        # Make a table with the results
        mis_val_table = pd.concat([mis_val, mis_val_percent], axis=1)
        # Rename the columns
        mis_val_table_ren_columns = mis_val_table.rename(
        columns = {0 : 'Missing Values', 1 : '% of Total Values'})
        # Sort the table by percentage of missing descending
        mis_val_table_ren_columns = mis_val_table_ren_columns[
            mis_val_table_ren_columns.iloc[:,1] != 0].sort_values(
        '% of Total Values', ascending=False).round(1)
        # Print some summary information
        print ("Your selected dataframe has " + str(df.shape[1]) + " columns.\n"
            "There are " + str(mis_val_table_ren_columns.shape[0]) +
              " columns that have missing values.")
        # Return the dataframe with missing information
        return mis_val_table_ren_columns
missing_values= missing_values_table(city_day)
missing_values.style.background_gradient(cmap='Reds')
```

- **步骤 4：缺失值处理**

```python
AQI_pivot = AQI.pivot(index='Date', columns='City', values='AQI')
AQI_pivot.fillna(method='bfill',inplace=True)
from plotly.subplots import make_subplots
import plotly.graph_objects as go
fig = make_subplots(
    rows=6, cols=1,
    #specs=[[{}, {}],
          # [{"colspan": 6}, None]],
    subplot_titles=("Ahmedabad","Bengaluru","Chennai","Delhi",'Hyderabad','Mumbai'))
fig.add_trace(go.Bar(x=AQI_pivot.index, y=AQI_pivot['Ahmedabad'],
                    marker=dict(color=AQI_pivot['Ahmedabad'],coloraxis="coloraxis")),
              1, 1)
fig.add_trace(go.Bar(x=AQI_pivot.index, y=AQI_pivot['Bengaluru'],
                    marker=dict(color=AQI_pivot['Bengaluru'], coloraxis="coloraxis")),
              2, 1)
fig.add_trace(go.Bar(x=AQI_pivot.index, y=AQI_pivot['Chennai'],
                    marker=dict(color=AQI_pivot['Chennai'], coloraxis="coloraxis")),
              3, 1)
fig.add_trace(go.Bar(x=AQI_pivot.index, y=AQI_pivot['Delhi'],
                    marker=dict(color=AQI_pivot['Delhi'], coloraxis="coloraxis")),
              4, 1)
fig.add_trace(go.Bar(x=AQI_pivot.index, y=AQI_pivot['Hyderabad'],
                    marker=dict(color=AQI_pivot['Hyderabad'], coloraxis="coloraxis")),
              5, 1)
```

- **步骤 5：特征工程**

```python
# Convert string to datetime64
city_day['Date'] = pd.to_datetime(city_day['Date'])
#city_day.set_index('Date',inplace=True)
```

- **步骤 6：保存/导出**

```python
#source: http://nicolasfauchereau.github.io/climatecode/posts/drawing-a-gauge-with-matplotlib/
from matplotlib.patches import Circle, Wedge, Rectangle
def gauge(labels=['GOOD','SATISFACTORY','MODERATE','POOR','VERY POOR','EXTREME'], \
          colors='jet_r', arrow=1, title='', fname=False):
    """
    some sanity checks first
"""
    N = len(labels)
    if arrow > N:
        raise Exception("\n\nThe category ({}) is greated than \
        the length\nof the labels ({})".format(arrow, N))
    """
    if colors is a string, we assume it's a matplotlib colormap
    and we discretize in N discrete colors
    """
    if isinstance(colors, str):
        cmap = cm.get_cmap(colors, N)
        cmap = cmap(np.arange(N))
        colors = cmap[::-1,:].tolist()
    if isinstance(colors, list):
        if len(colors) == N:
            colors = colors[::-1]
        else:
            raise Exception("\n\nnumber of colors {} not equal \
```

### 关键输出/现象（从 Notebook 输出中抽取）
- <class 'pandas.core.frame.DataFrame'> RangeIndex: 26219 entries, 0 to 26218 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 26219 non-null object 1 Date 26219 non-null object 2 PM2.5 219

### 文档结构（提取到的 Markdown 标题）
- `## An analysis of the COVID-19's Lockdown effect on the Pollution level in India`
- `## Objective`
- `## Types of Air Pollutants`
- `## Methodology`
- `# <a> 1. A first look at City level- daily data</a>`
- `## <a> 1.1 Missing Values </a>`
- `## <a> 1.2 Cities in the dataset</a>`
- `## <a> 1.3 Convert to Date Time format</a>`
- `## <a> 1.4 Data Availability</a>`
- `# <a>2. Analysing the complete City Level Daily Data</a>`
- `## <a> 2.1 Combining the Benzene, Toluene and Xylene levels into one column - BTX</a>`
- `## <a> 2.2 Combining the PM2.5 and PM10 into one column - Particulate Matter</a>`
- `## <a> 2.3 Subsetting columns</a>`
- `## <a> 2.3 Visualising yearly data </a>`
- `## <a> 2.4 Year and Month wise distribution </a>`
- `### <a> 2.4.1 NO<sub>2</sub> </a>`
- `### <a> 2.4.2 SO<sub>2</sub> </a>`
- `### <a> 2.4.3 BTX </a>`
- `### <a> 2.4.4 PM2.5 </a>`
- `### <a> 2.4.5 PM10 </a>`
- `# <a> 3. Most Polluted Indian Cities </a>`
- `# <a>4. Effect of Lockdown on AQI</a>`
- `## <a>4.1 AQI : Air Quality Index</a>`
- `## <a>4.2 AQI for some of the major cities of India</a>`
- `## <a> 4.3 AQI in 2020 </a>`
- `## <a> 4.4 AQI before and after Lockdown </a>`
- `# <a> 5 Effect of Lockdown on levels of Individual pollutants <a>`
- `## <a> 5.1 A comparison between pollution levels in 2020 VS 2019`
- `# <a> 6. Geographical Analysis using Dual Maps </a>`
- `# <a> 7. A look at Pollution levels through Satellites</a>`

### 评估/指标（若可从输出中捕捉到）
- （无）

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。
