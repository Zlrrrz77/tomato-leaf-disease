# 神经网络与深度学习课程设计：基于 CNN 的番茄叶片病害智能识别系统

## 1. 任务概述
基于卷积神经网络（ResNet18 迁移学习）对 PlantVillage 番茄叶片进行 10 类病害/健康状态识别，
要求测试集分类准确率不低于 90%。

## 2. 运行环境
| 项目 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.14.8（conda 环境名：`tomato`） |
| PyTorch | 2.14.1+cu126（见 `requirements.txt`） |
| 其他 | torchvision / datasets / pandas / scikit-learn / imagehash / matplotlib / seaborn |

安装方式：
```bash
conda create -n tomato python=3.10
conda activate tomato
pip install -r requirements.txt
```

## 3. 随机种子
全流程固定 `SEED = 42`（数据划分、训练初始化、DataLoader 顺序）。

## 4. 运行顺序
```bash
python download_tomato.py      # 下载 PlantVillage 并筛出番茄 10 类，保存为 ./tomato_dataset
python data_split.py           # 感知哈希去重 + 标签重映射(0~9) + 分层划分 8:1:1 -> split.csv
python baseline_train.py       # 训练 ResNet18 baseline -> baseline_resnet18.pt / baseline_confusion.csv
python plot_dataset_stat.py    # 类别分布图 -> dataset_dist.png
python plot_confusion.py       # 混淆矩阵热力图 -> confusion_matrix.png

# —— 数据侧重（马）的实验，可单独运行 ——
python data/check_quality.py                          # 质量核查 + 去重清单（约 20 秒）
python data/cross_domain.py                           # 跨域退化测试（约 40 秒）
python data/augment_exp.py --per-class 300 --epochs 3  # 增强对比（约 10 分钟）
python data/balance.py --epochs 2                     # 类别均衡（约 18 分钟）
```
> ⚠ `split.csv` 为全组统一划分文件，**任何人不得重新运行 data_split.py 覆盖**，否则结果不可比。

## 5. 基线结果（ResNet18 迁移学习，CPU 训练 12 epoch）
| 指标 | 数值 |
|---|---|
| 番茄样本总数 | 18,160 |
| 去重后有效样本 | 18,146 |
| 训练 / 验证 / 测试 | 14,516 / 1,815 / 1,815 |
| 测试集 Accuracy | **0.9928** |
| 测试集 Macro-F1 | **0.9937** |

各类召回率（测试集）：
| 类别 | Recall |
|---|---|
| Bacterial_spot | 0.9718 |
| Early_blight | 0.9900 |
| Late_blight | 0.9947 |
| Leaf_Mold | 1.0000 |
| Septoria_leaf_spot | 1.0000 |
| Spider_mites (Two-spotted) | 0.9821 |
| Target_Spot | 0.9929 |
| Tomato_Yellow_Leaf_Curl_Virus | 0.9981 |
| Tomato_mosaic_virus | 1.0000 |
| healthy | 1.0000 |

> 最弱类为 `Bacterial_spot`（0.9718），主要与 `Target_Spot`、`Early_blight` 混淆。

## 6. 目录说明
```
├── download_tomato.py      # 数据集获取
├── data_split.py           # 去重、标签重映射、分层划分
├── baseline_train.py       # ResNet18 基线训练与评测
├── plot_dataset_stat.py    # 类别分布可视化
├── plot_confusion.py       # 混淆矩阵可视化
├── split.csv               # 全组统一划分文件
├── baseline_confusion.csv  # 基线混淆矩阵（原始计数）
├── dataset_dist.png        # 类别分布图
├── confusion_matrix.png    # 混淆矩阵热力图
├── algo/                   # 算法侧重模块（注意力、损失函数、消融实验）
├── data/                   # 数据侧重模块（增强、均衡、跨域测试）
│   ├── dataset_utils.py    # 统一数据加载与索引映射（重建 keep_index）
│   ├── check_quality.py    # 数据质量核查：尺寸/亮度/清晰度/去重/划分校验
│   ├── cross_domain.py     # 跨域退化鲁棒性测试（五类退化 × 三级强度）
│   ├── augment_exp.py      # 四种数据增强策略对比（同域 vs 退化）
│   ├── balance.py          # 类别不均衡处理（加权 CE / 过采样）
│   ├── figs/               # 数据侧实验图
│   └── *.csv               # 逐图质量指标、重复清单、各实验结果表
├── system/                 # 工程侧重模块（轻量化、量化、界面）
├── docs/                   # 文档与实验记录（数据侧见 docs/数据侧实验记录.md）
└── tomato_dataset/         # 本地数据集（不入库，体积过大）
```

## 7. 数据说明
PlantVillage 原始数据集为实验室纯色背景，共 38 类、54,306 张，全部 256×256。
本项目采用其中番茄 10 类（1 健康 + 8 真菌/细菌病害 + 1 虫害），
类别体系为混合体系（含虫害与病毒类），报告中已注明。

## 8. 小组成员与分工

| 成员 | 姓名 | 负责模块 | 代码目录 | 对应报告章节 | 主要产出 |
|---|---|---|---|---|---|
| 组长 | 马 | 数据侧重：数据质量与泛化能力 | `data/` | 数据集构建与泛化分析 | 数据获取/去重/划分脚本、增强与跨域实验、报告统稿 |
| 组员1 | 夏侯 | 算法侧重：结构与损失设计 | `algo/` | 模型结构与损失函数设计 | 注意力模块、Focal Loss、消融实验表、Grad-CAM |
| 组员2 | 张 | 工程侧重：轻量化、部署与系统集成 | `system/` | 系统实现与部署 | 轻量骨干、量化/蒸馏、识别界面、性能对比 |

> 说明：
> 1. 全组共用同一份 `split.csv`（seed=42，分层 8:1:1），任何成员不得重新划分，以保证各实验结果可比。
> 2. 各成员代码归于独立目录，报告章节主线不同，图表互不重复。
> 3. 提交记录可通过 `git log --pretty=format:"%an %s"` 查看，作为分工依据。

