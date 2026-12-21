# data/balance.py
# 数据侧（马）：类别不均衡处理对比
#
# 现状：10 类样本量差距约 14 倍（黄化曲叶 4,285 张 vs 花叶病毒 298 张），
#       普通交叉熵会让模型偏向大类，小类召回率被牺牲。本脚本比较三种处理策略：
#     A 基线 CE                —— 不做处理，作为对照组
#     B 类别加权 CE            —— 损失按 w_c = (1/n_c)^0.5 加权（温和，不放大噪声）
#     C 加权采样（过采样）      —— WeightedRandomSampler 让每类等效出现次数相同，损失不变
#
# 评估：完整测试集（1,815 张）的整体 acc / macro-F1，以及每类召回率，
#       重点看最小类（花叶病毒，测试 38 张）和小类（早疫病 100 张）的召回是否被救回来。
#
# 用法（项目根目录）：
#   python data/balance.py                # 全量训练集、2 epoch
#   python data/balance.py --epochs 3
#
# 产出：data/balance_results.csv、data/balance_recall.csv、data/figs/fig_balance.png
# 说明：受 CPU 算力限制 epoch 较少，三者之间的相对差异是结论依据，绝对值不作最终精度。

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset_utils import CLASS_NAMES_CN, ROOT, TomatoDataset, get_keep_index, load_raw, load_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = ROOT / "data" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model():
    m = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 10)
    return m


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    yt, yp, conf = [], [], []
    for x, y in loader:
        p = torch.softmax(model(x), dim=1)
        c, idx = p.max(dim=1)
        yt.extend(y.numpy())
        yp.extend(idx.numpy())
        conf.extend(c.numpy())
    return np.asarray(yt), np.asarray(yp), float(np.mean(conf))


def run_one(strategy, args, train_df, test_df, ds_full, keep, train_tf, eval_tf):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_set = TomatoDataset(train_df, train_tf, ds=ds_full, keep=keep)
    counts = train_df.new_label_id.value_counts().sort_index()

    sampler = None
    weights = None
    if strategy == "B_类别加权CE":
        w = (1.0 / counts.values.astype(np.float64)) ** 0.5
        w = w / w.sum() * len(w)                       # 归一化，保持损失量级
        weights = torch.tensor(w, dtype=torch.float32)
    elif strategy == "C_加权采样":
        per_sample = train_df.new_label_id.map(lambda c: 1.0 / counts[c]).values.astype(np.float64)
        sampler = WeightedRandomSampler(torch.tensor(per_sample), num_samples=len(train_df), replacement=True)

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=(sampler is None), sampler=sampler, num_workers=0)
    test_loader = DataLoader(TomatoDataset(test_df, eval_tf, ds=ds_full, keep=keep),
                             batch_size=64, shuffle=False, num_workers=0)

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss(weight=weights)

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot, cnt = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * y.size(0)
            cnt += y.size(0)
        print(f"  [{strategy}] epoch {ep + 1}/{args.epochs} loss {tot / cnt:.4f} ({time.time() - t0:.0f}s)")

    yt, yp, conf = evaluate(model, test_loader)
    acc = float(accuracy_score(yt, yp))
    f1 = float(f1_score(yt, yp, average="macro"))
    cm = confusion_matrix(yt, yp, labels=list(range(10)))
    recall = cm.diagonal() / cm.sum(axis=1)
    print(f"  [{strategy}] test acc {acc:.4f} | macro-F1 {f1:.4f} | 最小类召回 {recall[8]:.4f}")
    return {"strategy": strategy, "test_acc": round(acc, 4), "test_macro_f1": round(f1, 4),
            "min_class_recall": round(float(recall[8]), 4), "mean_conf": round(conf, 4),
            "seconds": round(time.time() - t0, 1)}, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    df = load_split()
    ds_full = load_raw()
    keep = get_keep_index()
    train_df = df[df.subset == "train"].reset_index(drop=True)
    test_df = df[df.subset == "test"].reset_index(drop=True)

    cnt = train_df.new_label_id.value_counts().sort_index()
    print("训练集类别分布：")
    for c, v in cnt.items():
        print(f"  {c} {CLASS_NAMES_CN[c]:16s} {v:5d}  占比 {v / len(train_df) * 100:5.2f}%")
    print(f"  最大/最小 = {cnt.max() / cnt.min():.1f} : 1")

    train_tf = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

    rows, recalls = [], {}
    for s in ["A_基线CE", "B_类别加权CE", "C_加权采样"]:
        print(f"\n===== {s} =====")
        r, rec = run_one(s, args, train_df, test_df, ds_full, keep, train_tf, eval_tf)
        rows.append(r)
        recalls[s] = rec

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "data" / "balance_results.csv", index=False, encoding="utf-8-sig")

    rec_df = pd.DataFrame(recalls, index=[f"{i}_{CLASS_NAMES_CN[i]}" for i in range(10)])
    rec_df.to_csv(ROOT / "data" / "balance_recall.csv", encoding="utf-8-sig")
    print("\n==== 各类召回率 ====")
    print(rec_df.round(4).to_string())

    # 图：左=整体指标，右=各类召回对比
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=200)
    x = np.arange(len(res))
    w = 0.35
    axes[0].bar(x - w / 2, res.test_acc, w, label="准确率", color="#4c78a8")
    axes[0].bar(x + w / 2, res.test_macro_f1, w, label="Macro-F1", color="#f2a900")
    for i, r in res.iterrows():
        axes[0].text(i - w / 2, r.test_acc + 0.003, f"{r.test_acc:.3f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, r.test_macro_f1 + 0.003, f"{r.test_macro_f1:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(res.strategy, fontsize=9)
    lo = max(0.0, res.test_acc.min() - 0.05)
    axes[0].set_ylim(lo, 1.02)
    axes[0].set_ylabel("测试集指标")
    axes[0].set_title("整体指标对比")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25, axis="y")

    for s, color, mk in zip(recalls, ["#4c78a8", "#f2a900", "#e45756"], ["o", "s", "^"]):
        axes[1].plot(range(10), recalls[s], mk + "-", color=color, label=s, lw=1.6, ms=5)
    axes[1].set_xticks(range(10))
    axes[1].set_xticklabels(CLASS_NAMES_CN, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("测试集召回率")
    axes[1].set_title("各类召回率（小类是关键）")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_balance.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\n图：{FIG_DIR / 'fig_balance.png'}")


if __name__ == "__main__":
    main()