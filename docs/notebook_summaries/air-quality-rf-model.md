## Import Needed Libraries
- **来源文件**：`前人方法/air-quality-rf-model.ipynb`
- **单元格统计**：markdown=8, code=25, raw=0, other=0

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
df=pd.read_csv('/kaggle/input/air-quality-data-in-india/city_day.csv')
df
```

- **步骤 2：查看数据与字段**

```python
df.info()
```

- **步骤 3：缺失值分析**

```python
df.isnull().sum()
```

- **步骤 4：缺失值处理**

```python
df = df.sort_values(["City", "Date"])
df = df.groupby("City").apply(
    lambda g: g.interpolate(method="linear")
).reset_index(drop=True)
```

- **步骤 5：特征工程**

```python
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek
```

- **步骤 6：划分数据集**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
```

- **步骤 7：标准化/编码**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
```

- **步骤 8：建模(树模型)**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
```

- **步骤 9：评估**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
```

### 关键输出/现象（从 Notebook 输出中抽取）
- <class 'pandas.core.frame.DataFrame'> RangeIndex: 29531 entries, 0 to 29530 Data columns (total 16 columns): # Column Non-Null Count Dtype --- ------ -------------- ----- 0 City 29531 non-null object 1 Date 29531 non-null object 2 PM2.5 249
- Accuracy: 0.99
- precision recall f1-score support 0 1.00 1.00 1.00 1718 1 0.99 1.00 0.99 995 2 0.97 0.97 0.97 441 3 1.00 1.00 1.00 1897 4 0.98 0.83 0.90 109 5 0.97 0.97 0.97 573 accuracy 0.99 5733 macro avg 0.98 0.96 0.97 5733 weighted avg 0.99 0.99 0.99 5

### 文档结构（提取到的 Markdown 标题）
- `# Import Needed Libraries`
- `# Analysis`
- `# Feature Engineering`
- `# Encoding`
- `# Feature Selection`
- `# Train Test Split`
- `# Scaling`
- `# Random Forest Model`

### 评估/指标（若可从输出中捕捉到）
- Accuracy: 0.99
- precision recall f1-score support 0 1.00 1.00 1.00 1718 1 0.99 1.00 0.99 995 2 0.97 0.97 0.97 441 3 1.00 1.00 1.00 1897 4 0.98 0.83 0.90 109 5 0.97 0.97 0.97 573 accuracy 0.99 5733 macro avg 0.98 0.96

### 本地运行要点（迁移自 Kaggle 的常见改动）
- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。
- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。

### 备注
- 路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。
- 存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。
- 同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。
