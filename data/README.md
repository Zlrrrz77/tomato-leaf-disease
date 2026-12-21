# data —— 数据侧代码归档（马）

本目录存放数据侧重线的全部脚本与实测产物，答辩时可直接按模块查看分工。

说明：

1. 目录里既有本模块自己写的脚本（`dataset_utils.py`、`check_quality.py`、`cross_domain.py`、`augment_exp.py`、`balance.py`），也有 3 个**从项目根目录复制进来的上游脚本**（`download_tomato.py`、`data_split.py`、`plot_dataset_stat.py`）。后者原文件仍留在根目录，因为训练脚本和其他人也在用，搬走会断掉依赖；**以原位置的文件为准**，改动先改原文件再同步过来。
2. ⚠️ **`data_split.py` 不要再运行**。它会把 `split.csv` 整个重写，而全组三人的训练、评估、报告数据都基于 2026-12-17 冻结的那一份划分（seed=42、去重后 18,146 张、14,516/1,815/1,815）。此处的副本仅作归档与阅读用途。
3. 所有脚本在项目根目录 `D:\m\PythonProject3` 下运行，输入输出路径按项目根写死。

## 文件清单

| 文件 | 原位置 | 作用 | 主要产物 |
|---|---|---|---|
| `download_tomato.py` | 项目根目录 | 从 `Treelar/plant_village` 下载并筛出 10 类番茄样本（走 hf-mirror 镜像） | `tomato_dataset/` |
| `data_split.py` | 项目根目录 | phash 去重 → 原始标签 29—38 重映射为 0—9 → 8:1:1 分层划分（seed=42） | `split.csv`（**已冻结，勿重跑**） |
| `plot_dataset_stat.py` | 项目根目录 | 读 `split.csv` 画各子集类别分布柱状图 | `dataset_dist.png` |
| `dataset_utils.py` | 本目录 | 公共加载工具：统一读 `split.csv`、修正 `local_index` 到原始下标的语义、重建去重索引 | `data/keep_index.npy` |
| `check_quality.py` | 本目录 | 质量核查：尺寸/模式/亮度/对比度/清晰度统计、phash 判重、划分均衡与跨子集泄漏校验 | `quality_metrics.csv`、`duplicates.csv`、`quality_summary.csv`、`split_balance.csv`、`fig_q_brightness.png`、`fig_q_sharpness.png`、`fig_q_split.png` |
| `cross_domain.py` | 本目录 | 跨域鲁棒性：测试集上施加五类退化（模糊、噪声、低照度、压缩、遮挡等），量化精度与拒识率随域偏移的变化 | `robust_results.csv`、`fig_robust.png` |
| `augment_exp.py` | 本目录 | 增强策略对比：无增强 / 几何 / 几何+颜色 / 几何+颜色+擦除四组，同骨干同子集同种子 | `augment_results.csv`、`fig_augment.png` |
| `balance.py` | 本目录 | 类别不均衡处理对比：基线 CE / 类别加权 CE / 加权采样过采样三组，附各类召回 | `balance_results.csv`、`balance_recall.csv`、`fig_balance.png` |

## 运行方式

在项目根目录 `D:\m\PythonProject3` 下执行（conda 环境 `tomato`）：

```powershell
python data/check_quality.py
python data/cross_domain.py
python data/augment_exp.py
python data/balance.py
python data/plot_dataset_stat.py
```

`download_tomato.py` 与 `data_split.py` 只在最初建数据时跑过一次，**现在不需要再跑**。

## 与报告对应关系

- 第 3.1 节「数据来源与数据准备」：`download_tomato.py` → `data_split.py`，标签重映射表与 18,146 / 14,516 / 1,815 / 1,815 三个数字均来自其控制台输出。
- 第 3.1.2 节「数据清洗与去重」：`check_quality.py` 的 `duplicates.csv` 与 `quality_summary.csv`。
- 第 5 章「质量核查 / 增强对比 / 类别均衡 / 跨域鲁棒」四组实验：分别对应 `check_quality.py`、`augment_exp.py`、`balance.py`、`cross_domain.py` 的 csv 与配图。