# Air Quality Prediction Project

空气质量预测项目 - 使用深度学习模型进行空气质量指数(AQI)预测与分析

## 项目结构

```
├── datasets/          # 数据集目录
├── docs/              # 文档和报告
├── experiments/       # 实验配置
├── LaTEX/             # LaTEX论文源文件
├── results/           # 实验结果
├── scripts/           # 训练和评估脚本
├── src/               # 源代码模块
└── third_party/       # 第三方模型实现
```

## 功能特点

- 📊 **数据分析**: 空气质量数据探索与可视化
- 🤖 **深度学习模型**: LSTM、DCRNN、GraphWaveNet、Transformer等模型
- 📈 **预测能力**: 多步空气质量指数(AQI)预测
- 🧪 **实验框架**: 支持多轮实验和参数调优
- 📝 **论文生成**: 自动生成LaTEX论文

## 环境要求

- Python 3.10+
- PyTorch 2.0+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据集

项目使用印度中央污染控制委员会(CPCB)的空气质量数据集：
- `city_day.csv` - 城市日级别空气质量数据
- `city_hour.csv` - 城市小时级别空气质量数据
- `station_day.csv` - 监测站日级别数据
- `station_hour.csv` - 监测站小时级别数据
- `stations.csv` - 监测站信息

## 主要模块

### src/aq/
- `config.py` - 配置管理
- `utils.py` - 工具函数
- `plotting.py` - 绘图工具
- `train_dataloader.py` - 数据加载器
- `torch_metrics.py` - 指标计算
- `stratified_regression.py` - 分层回归

### scripts/
- `stage_a_train.py` - Stage A: 基础模型训练
- `stage_b_train.py` - Stage B: 进阶模型训练
- `stage_c_train.py` - Stage C: GraphPrompt模型
- `paper_eval_suite.py` - 论文评估套件

## 使用方法

### 训练模型

```bash
# Stage A - 基础模型
python scripts/stage_a_train.py

# Stage B - 进阶模型
python scripts/stage_b_train.py

# Stage C - GraphPrompt
python scripts/stage_c_train.py
```

### 运行评估

```bash
python scripts/paper_eval_suite.py
```

## 实验阶段

| 阶段 | 目标 | 模型 |
|------|------|------|
| Stage A | 基准线建立 | LSTM, Persistence |
| Stage B | 图神经网络 | DCRNN, GraphWaveNet |
| Stage C | GraphPrompt | GraphPrompt-Tuning |

## 第三方模型

- **Graph-WaveNet**: 基于图的时序预测模型
- **MTGNN**: 多任务图神经网络
- **UrbanDiT**: 城市扩散模型

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request！
