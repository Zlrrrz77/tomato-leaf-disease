# data/check_quality.py
# 数据侧（马）：数据质量核查
#
# 一次遍历完成四件事：
#   1) 逐图统计尺寸 / 颜色模式 / 亮度 / 对比度 / 清晰度（拉普拉斯方差），输出 quality_metrics.csv
#   2) 用 phash 判重，输出重复清单 duplicates.csv，并缓存去重保留下标 keep_index.npy
#   3) 校验 split.csv 的划分是否分层均衡、是否存在跨子集泄漏
#   4) 出三张报告可直接用的图
#
# 用法（项目根目录）：
#   python data/check_quality.py
#
# 预计耗时：CPU 约 4~6 分钟（18160 张 256×256）

import time
from pathlib import Path

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset_utils import CLASS_NAMES_CN, ROOT, get_keep_index, load_raw, load_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = ROOT / "data" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def laplacian_var(gray: np.ndarray) -> float:
    """3×3 拉普拉斯响应的方差，值越大越清晰（与原 cv2.Laplacian().var() 等价）"""
    a = gray.astype(np.float32)
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def scan_all():
    """遍历全部样本，返回逐图指标 DataFrame 与重复记录 DataFrame"""
    ds = load_raw()
    n = len(ds)
    rows, dups = [], []
    seen = {}          # phash -> 首次出现的原始下标
    keep = []

    t0 = time.time()
    for idx in range(n):
        item = ds[idx]
        img = item["image"].convert("RGB")
        label = int(item["label"])

        gray = np.asarray(img.convert("L"), dtype=np.uint8)
        ph = str(imagehash.phash(img))

        if ph in seen:
            dups.append({
                "keep_raw_idx": seen[ph],
                "dup_raw_idx": idx,
                "label_id": label,
                "phash": ph,
            })
        else:
            seen[ph] = idx
            keep.append(idx)

        rows.append({
            "raw_idx": idx,
            "label_id": label,
            "width": img.width,
            "height": img.height,
            "mode": item["image"].mode,
            "brightness": round(float(gray.mean()), 2),
            "contrast": round(float(gray.std()), 2),
            "sharpness": round(laplacian_var(gray), 2),
            "phash": ph,
        })

        if (idx + 1) % 4000 == 0:
            el = time.time() - t0
            print(f"  已扫描 {idx + 1}/{n}  用时 {el:.0f}s  预计剩余 {el / (idx + 1) * (n - idx - 1):.0f}s")

    print(f"扫描完成，共 {n} 张，用时 {time.time() - t0:.0f}s")

    metrics = pd.DataFrame(rows)
    # 原始标签是 PlantVillage 38 类编号（番茄对应 29~38），这里补上 0~9 的映射，
    # 与 split.csv 的 new_label_id 保持一致，否则按类别分组会全部落空
    old_ids = sorted(metrics.label_id.unique())
    label_map = {old: new for new, old in enumerate(old_ids)}
    metrics["new_label_id"] = metrics.label_id.map(label_map)
    print(f"标签映射：{label_map}")
    return metrics, pd.DataFrame(dups), np.asarray(keep, dtype=np.int64)


def check_split(metrics: pd.DataFrame) -> pd.DataFrame:
    """把指标挂到统一划分上，检查分层均衡与泄漏"""
    df = load_split()
    keep = get_keep_index()
    pos_of_raw = {int(r): i for i, r in enumerate(keep)}     # 原始下标 -> ds_clean 位置

    metrics = metrics[metrics.phash.notna()].copy()
    df["label_cn"] = df.new_label_id.map(dict(enumerate(CLASS_NAMES_CN)))

    # 划分比例
    ratio = df.groupby("subset").size()
    print("\n==== 划分规模 ====")
    for k in ["train", "val", "test"]:
        print(f"  {k:5s} {ratio.get(k, 0):6d}  占比 {ratio.get(k, 0) / len(df) * 100:5.2f}%")

    # 各类在 train/val/test 的占比是否接近 8:1:1（分层划分的判据）
    tab = pd.crosstab(df.new_label_id, df.subset)
    for c in ["train", "val", "test"]:
        if c not in tab:
            tab[c] = 0
    tab = tab[["train", "val", "test"]]
    tab["total"] = tab.sum(axis=1)
    tab["train_ratio"] = (tab.train / tab.total).round(3)
    tab["val_ratio"] = (tab.val / tab.total).round(3)
    tab["test_ratio"] = (tab.test / tab.total).round(3)
    tab["label_cn"] = [CLASS_NAMES_CN[i] for i in tab.index]
    print("\n==== 各类划分比例（应接近 0.8 / 0.1 / 0.1）====")
    print(tab[["label_cn", "train", "val", "test", "train_ratio", "val_ratio", "test_ratio"]].to_string(index=False))

    # 泄漏检查：同一个 phash 是否跨子集
    ph_by_idx = metrics.set_index("raw_idx").phash
    df["phash"] = [ph_by_idx.get(int(keep[i])) for i in df.local_index]
    cross = df.groupby("phash").subset.nunique()
    leaked = int((cross > 1).sum())
    print(f"\n==== 泄漏检查 ====")
    print(f"  跨子集重复的图像指纹组数：{leaked}（0 表示无泄漏）")

    return df, tab


def make_figures(metrics: pd.DataFrame, df: pd.DataFrame, tab: pd.DataFrame):
    # 图1：亮度分布 + 各类亮度箱线图
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=200)
    axes[0].hist(metrics.brightness, bins=50, color="#5b8ff9", edgecolor="white")
    axes[0].set_xlabel("平均亮度")
    axes[0].set_ylabel("图像数量")
    axes[0].set_title("全部样本亮度分布")
    axes[0].grid(alpha=0.25)

    data = [metrics[metrics.new_label_id == c].brightness.values for c in range(10)]
    bp = axes[1].boxplot(data, patch_artist=True, widths=0.6,
                         medianprops=dict(color="#d62728", linewidth=1.2))
    for p in bp["boxes"]:
        p.set_facecolor("#a7c7f9")
        p.set_edgecolor("#4c78a8")
    axes[1].set_xticks(range(1, 11))
    axes[1].set_xticklabels(CLASS_NAMES_CN, rotation=45, ha="right", fontsize=8)
    axes[1].set_ylabel("平均亮度")
    axes[1].set_title("各类别亮度分布")
    axes[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_q_brightness.png", bbox_inches="tight")
    plt.close(fig)

    # 图2：清晰度分布（对数刻度）+ 各类中位数
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=200)
    axes[0].hist(np.log10(metrics.sharpness.replace(0, np.nan).dropna()), bins=50,
                 color="#5ad8a6", edgecolor="white")
    axes[0].set_xlabel("log10(拉普拉斯方差)")
    axes[0].set_ylabel("图像数量")
    axes[0].set_title("全部样本清晰度分布")
    axes[0].grid(alpha=0.25)

    med = [metrics[metrics.new_label_id == c].sharpness.median() for c in range(10)]
    axes[1].barh(range(10), med, color="#7ecba1", edgecolor="#3d8f6a")
    axes[1].set_yticks(range(10))
    axes[1].set_yticklabels(CLASS_NAMES_CN, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("清晰度中位数（拉普拉斯方差）")
    axes[1].set_title("各类别清晰度对比")
    axes[1].grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_q_sharpness.png", bbox_inches="tight")
    plt.close(fig)

    # 图3：三类子集的类别分布（堆叠柱）
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=200)
    x = np.arange(10)
    w = 0.26
    colors = {"train": "#5b8ff9", "val": "#f6bd16", "test": "#5ad8a6"}
    for i, s in enumerate(["train", "val", "test"]):
        ax.bar(x + (i - 1) * w, tab[s].values, w, label=s, color=colors[s], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES_CN, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("样本数")
    ax.set_title("各子集类别分布（8:1:1 分层划分）")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_q_split.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\n图表已保存到 {FIG_DIR}")


def main():
    metrics, dups, keep = scan_all()

    # 缓存去重下标，供后续训练/实验复用
    np.save(ROOT / "data" / "keep_index.npy", keep)
    metrics.to_csv(ROOT / "data" / "quality_metrics.csv", index=False, encoding="utf-8-sig")
    dups.to_csv(ROOT / "data" / "duplicates.csv", index=False, encoding="utf-8-sig")
    print(f"去重保留 {len(keep)} 张，重复 {len(dups)} 张，清单见 data/duplicates.csv")

    # 尺寸一致性
    sizes = metrics.groupby(["width", "height"]).size().sort_values(ascending=False)
    print("\n==== 尺寸分布 ====")
    print(sizes.head(10).to_string())
    print("颜色模式：", metrics["mode"].value_counts().to_dict())

    df, tab = check_split(metrics)
    tab.to_csv(ROOT / "data" / "split_balance.csv", encoding="utf-8-sig")

    # 质量摘要（供报告引用）
    summary = pd.DataFrame([{
        "样本总数": int(len(metrics)),
        "去重后": int(len(keep)),
        "重复数": int(len(dups)),
        "尺寸统一": bool(metrics.width.nunique() == 1 and metrics.height.nunique() == 1),
        "平均亮度": round(float(metrics.brightness.mean()), 2),
        "亮度标准差": round(float(metrics.brightness.std()), 2),
        "亮度范围": f"{metrics.brightness.min():.1f}~{metrics.brightness.max():.1f}",
        "清晰度中位数": round(float(metrics.sharpness.median()), 1),
        "清晰度最小": round(float(metrics.sharpness.min()), 1),
        "过暗样本(<40)": int((metrics.brightness < 40).sum()),
        "过曝样本(>220)": int((metrics.brightness > 220).sum()),
        "模糊样本(清晰度<50)": int((metrics.sharpness < 50).sum()),
    }])
    summary.to_csv(ROOT / "data" / "quality_summary.csv", index=False, encoding="utf-8-sig")
    print("\n==== 质量摘要 ====")
    print(summary.T.to_string(header=False))

    make_figures(metrics, df, tab)


if __name__ == "__main__":
    main()