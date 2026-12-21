# algo —— 算法侧代码归档（夏侯）

本目录存放算法侧重线的代码文件，用于答辩时按模块查看分工。

需要说明的几点：

1. **这里的 4 个 .py 都是副本**，原文件仍保留在原位置。原因是这几个脚本工程侧、数据侧也在调用（共用同一份 `split.csv` 与 `tomato_dataset`），直接搬走会让别人的流程断掉。
2. **以原位置的文件为准**。要改算法侧实现，先改原文件，再覆盖复制到本目录，不要反过来。
3. 所有脚本都依赖项目根目录的数据约定：`split.csv`（划分冻结，不要重跑生成）、`tomato_dataset/`（HuggingFace datasets 格式）。运行时统一在项目根目录执行。

## 文件清单

| 文件 | 原位置 | 作用 | 主要产物 |
|---|---|---|---|
| `baseline_train.py` | 项目根目录 | ResNet18 基线训练：10 轮、Adam、交叉熵，训练结束输出测试集准确率、宏平均 F1 与混淆矩阵 | `baseline_resnet18.pt`、`baseline_confusion.csv` |
| `train_system.py` | `system/train_system.py` | 骨干对比训练：`--backbone` 可选 resnet18 / resnet50 / mobilenet_v3_small / mobilenet_v3_large，同时统计参数量、权重体积、单张推理耗时 | 权重 `.pt`、追加写入 `system/results.csv` |
| `measure_efficiency.py` | `system/measure_efficiency.py` | 效率实测：参数量、FLOPs（FlopCounterMode）、量化前后层构成与位宽、算子级耗时占比 | `system/efficiency_measured.json` |
| `plot_confusion.py` | 项目根目录 | 读 `baseline_confusion.csv` 画混淆矩阵热力图（行归一化） | `confusion_matrix.png` |

## 运行方式

在项目根目录 `D:\m\PythonProject3` 下执行（conda 环境 `tomato`）：

```powershell
python algo/baseline_train.py
python algo/train_system.py --backbone mobilenet_v3_small
python algo/measure_efficiency.py
python algo/plot_confusion.py
```

注意 `measure_efficiency.py` 内部用 `__file__` 反推项目根，因此放在 `algo/` 下运行也能正确定位权重，输出仍然写回 `system/efficiency_measured.json`。

## 与报告对应关系

- 报告第 3 章「模型设计」的参数与结构依据来自 `train_system.py` 的统计口径。
- 报告第 5 章「结果分析」的 FLOPs、逐层量化清点、算子级耗时占比三组数据来自 `measure_efficiency.py` 的输出 `efficiency_measured.json`（2026-12-21 实测）。
- 报告 5.2 节的混淆矩阵与分类别召回来自 `baseline_train.py` → `baseline_confusion.csv` → `plot_confusion.py`。