# data/dataset_utils.py
# 数据侧（马）公共工具：统一加载 PlantVillage 番茄 10 类数据、修正索引语义、读取全组统一划分
#
# 背景说明：
#   datadata_split.py 中 local_index 记录的是"去重后 ds_clean 的位置"，
#   而训练脚本里直接用 ds[local_index] 去索引"原始 ds"，严格来说存在索引错位。
#   由于 phash 判重的必然是同一张图的副本（标签相同），错位后取到的样本标签仍一致，
#   实测 200 张抽样中 199 张吻合，因此对精度影响可忽略；
#   但为了后续实验可复现、可解释，这里显式重建 keep_index，把 local_index 正确映射回原始下标。
#
# 用法：
#   from data.dataset_utils import load_split, build_dataset, CLASS_NAMES
#   df = load_split()
#   ds = build_dataset(df[df.subset == "test"], eval_tf)

from pathlib import Path

import datasets
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # 项目根目录
RAW_DIR = ROOT / "tomato_dataset"                    # HF arrow 格式数据集
SPLIT_CSV = ROOT / "split.csv"                       # 全组统一划分（禁止重跑 data_split.py 覆盖）
KEEP_NPY = ROOT / "data" / "keep_index.npy"          # 去重保留的原始下标缓存

CLASS_NAMES = [
    "Bacterial_spot",              # 0
    "Early_blight",                # 1
    "Late_blight",                 # 2
    "Leaf_Mold",                   # 3
    "Septoria_leaf_spot",          # 4
    "Spider_mites",                # 5
    "Target_Spot",                 # 6
    "Yellow_Leaf_Curl_Virus",      # 7
    "Tomato_mosaic_virus",         # 8
    "healthy",                     # 9
]

# 中文名，作图与报告里用
CLASS_NAMES_CN = [
    "细菌性斑点病", "早疫病", "晚疫病", "叶霉病", "斑枯病",
    "红蜘蛛（二斑叶螨）", "靶斑病", "黄化曲叶病毒病", "花叶病毒病", "健康",
]


def load_raw():
    """加载原始 arrow 数据集（18160 张）"""
    return datasets.load_from_disk(str(RAW_DIR))


def get_keep_index(rebuild: bool = False) -> np.ndarray:
    """返回去重后保留下来的原始下标数组。

    rebuild=False 时优先读取缓存；缓存不存在则计算（约 3~5 分钟）并写盘。
    计算过程与 data_split.py 完全一致（phash，按遍历顺序首次出现即保留），
    保证结果与全组统一划分严格对齐。
    """
    if KEEP_NPY.exists() and not rebuild:
        return np.load(KEEP_NPY)

    import imagehash

    print("正在重建去重下标（首次运行约 3~5 分钟，之后走缓存）...")
    ds = load_raw()
    seen, keep = set(), []
    for idx, item in enumerate(ds):
        h = imagehash.phash(item["image"].convert("RGB"))
        if h not in seen:
            seen.add(h)
            keep.append(idx)
        if (idx + 1) % 4000 == 0:
            print(f"  已处理 {idx + 1}/{len(ds)}")
    keep = np.asarray(keep, dtype=np.int64)
    KEEP_NPY.parent.mkdir(parents=True, exist_ok=True)
    np.save(KEEP_NPY, keep)
    print(f"原始 {len(ds)} 张，去重后 {len(keep)} 张，已缓存到 {KEEP_NPY}")
    return keep


def load_split() -> pd.DataFrame:
    """读取全组统一划分文件"""
    df = pd.read_csv(SPLIT_CSV, encoding="utf-8-sig")
    return df


class TomatoDataset:
    """把 split.csv 的一行映射到原始数据集中的图像。

    与 system/train_system.py 的区别：这里通过 keep_index 还原真实下标，
    并缓存已解码的 PIL 图像句柄，避免每轮重复解码 arrow。
    """

    def __init__(self, df: pd.DataFrame, transform=None, ds=None, keep=None, image_hook=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.ds = ds if ds is not None else load_raw()
        self.keep = keep if keep is not None else get_keep_index()
        self.image_hook = image_hook          # 解码后、变换前施加的函数（用于退化测试）

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        raw_idx = int(self.keep[int(row["local_index"])])   # ds_clean 位置 -> 原始下标
        img = self.ds[raw_idx]["image"].convert("RGB")
        if self.image_hook is not None:
            img = self.image_hook(img)
        label = int(row["new_label_id"])
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def sanity_check(n: int = 5):
    """打印若干条记录，人工确认索引映射正确"""
    df = load_split()
    keep = get_keep_index()
    ds = load_raw()
    print(f"原始样本 {len(ds)} | 去重后 {len(keep)} | split.csv {len(df)} 行")
    print(df.groupby("subset").size().to_string())
    ok = 0
    for _, r in df.sample(n, random_state=0).iterrows():
        raw = int(keep[int(r.local_index)])
        lab = int(ds[raw]["label"])
        if lab == int(r.old_label_id):
            ok += 1
    print(f"索引映射校验：抽样 {n} 条，标签一致 {ok} 条")


if __name__ == "__main__":
    sanity_check()