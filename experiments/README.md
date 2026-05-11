## 实验协议（统一口径）

本目录用于把 A/B/C 的实验口径固定下来，避免“不同数据粒度/不同切分方式”导致结果无法比较。

- **协议文件**：`experiments/protocol.json`
- **切分方式**：统一采用 **按时间顺序切分**（train/val/test）
- **核心指标**：MAE / RMSE

后续所有 sweep/消融实验都应：
- 读取 `protocol.json` 的默认配置
- 在 `results/<stage>/` 下写入 `*_metrics.json`（并带上 config）

