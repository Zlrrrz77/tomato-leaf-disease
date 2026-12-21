# data/augment_exp.py
# 数据侧（马）：数据增强策略对比实验
#
# 实验设计：
#   同一骨干（MobileNetV3-small，ImageNet 预训练）、同一训练子集、同一随机种子，
#   只改变训练期增强策略，比较四组：
#     A 无增强        —— 只做 Resize + 归一化，作为下界对照
#     B 几何增强      —— 翻转 + 旋转 + 随机裁剪（等效现有 baseline 的增强强度，加了裁剪）
#     C 几何+颜色     —— B 再加亮度/对比度/饱和度抖动（针对田间光照差异）
#     D 全量增强      —— C 再加随机擦除 + MixUp（针对遮挡与背景干扰）
#
#   评估两个口径：
#     1) clean val：同域验证集（1,815 张）—— 回答"增强会不会损害理想条件下的精度"
#     2) corrupt val：固定退化子集（低光照 L1 + 模糊 L1 + 低分辨率 L1 叠加）—— 回答"增强是否真的提升鲁棒性"
#   第 2 个口径是本实验的关键：PlantVillage 同域精度早已饱和（99%+），增强的价值只有在域偏移下才看得出来。
#
# 用法（项目根目录）：
#   python data/augment_exp.py                      # 默认每类 200 张、3 epoch
#   python data/augment_exp.py --per-class 300 --epochs 4
#
# 产出：data/augment_results.csv + data/figs/fig_augment.png
# 说明：受 CPU 算力限制采用训练子集与少量 epoch，结论用于四组之间的相对比较，不作为最终模型精度。

import argparse
import io
import json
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
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from dataset_utils import ROOT, TomatoDataset, get_keep_index, load_raw, load_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = ROOT / "data" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = ROOT / "data" / "augment_ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def make_transforms():
    """返回 {配置名: (训练增强, 说明)}"""
    base = [T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)]
    geo = [
        T.Resize((240, 240)),
        T.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(p=0.2),
        T.RandomRotation(20),
    ]
    color = [T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02)]
    return {
        "A_无增强": (T.Compose(base), "仅缩放归一化"),
        "B_几何增强": (T.Compose(geo + [T.ToTensor(), T.Normalize(MEAN, STD)]),
                     "随机裁剪+翻转+旋转"),
        "C_几何+颜色": (T.Compose(geo + color + [T.ToTensor(), T.Normalize(MEAN, STD)]),
                      "B + 亮度/对比度/饱和度抖动"),
        "D_全量增强": (T.Compose(geo + color + [T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(p=0.35)]),
                    "C + 随机擦除，训练时再加 MixUp"),
    }


def corrupt(img: Image.Image) -> Image.Image:
    """固定强度的组合退化，模拟田间采集（低光 gamma=1.6 + 轻微失焦 + 半分辨率）"""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    img = Image.fromarray((np.clip(arr ** 1.6, 0, 1) * 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(1.5))
    img = img.resize((128, 128), Image.BICUBIC).resize((256, 256), Image.BICUBIC)
    return img


def build_model():
    m = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 10)
    return m


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    yt, yp = [], []
    for x, y in loader:
        yp.extend(model(x).argmax(1).numpy())
        yt.extend(y.numpy())
    return float(accuracy_score(yt, yp)), float(f1_score(yt, yp, average="macro"))


def mixup_batch(x, y, alpha=0.2):
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0))
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def run_one(name, train_tf, desc, args, train_df, val_df, corrupt_df, ds_full, keep, eval_tf):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_loader = DataLoader(
        TomatoDataset(train_df, train_tf, ds=ds_full, keep=keep),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
    )
    clean_loader = DataLoader(
        TomatoDataset(val_df, eval_tf, ds=ds_full, keep=keep),
        batch_size=64, shuffle=False, num_workers=0,
    )
    corrupt_loader = DataLoader(
        TomatoDataset(corrupt_df, eval_tf, ds=ds_full, keep=keep, image_hook=corrupt),
        batch_size=64, shuffle=False, num_workers=0,
    )

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss()
    use_mixup = name.startswith("D")

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot, cnt = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad()
            if use_mixup:
                xm, ya, yb, lam = mixup_batch(x, y)
                out = model(xm)
                loss = lam * crit(out, ya) + (1 - lam) * crit(out, yb)
            else:
                loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * y.size(0)
            cnt += y.size(0)
        ca, cf = evaluate(model, clean_loader)
        print(f"  [{name}] epoch {ep + 1}/{args.epochs} loss {tot / cnt:.4f} "
              f"clean_acc {ca:.4f} ({time.time() - t0:.0f}s)")

    ca, cf = evaluate(model, clean_loader)
    ra, rf = evaluate(model, corrupt_loader)
    torch.save(model.state_dict(), CKPT_DIR / f"mv3s_{name}.pt")
    print(f"  [{name}] 完成 clean acc {ca:.4f} / corrupt acc {ra:.4f}")
    return {
        "strategy": name,
        "desc": desc,
        "clean_acc": round(ca, 4),
        "clean_macro_f1": round(cf, 4),
        "corrupt_acc": round(ra, 4),
        "corrupt_macro_f1": round(rf, 4),
        "drop": round(ca - ra, 4),
        "train_n": len(train_df),
        "epochs": args.epochs,
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    df = load_split()
    ds_full = load_raw()
    keep = get_keep_index()

    # 训练子集：分层抽样，固定种子
    tr = df[df.subset == "train"]
    parts = []
    for c in sorted(tr.new_label_id.unique()):
        g = tr[tr.new_label_id == c]
        parts.append(g.sample(min(args.per_class, len(g)), random_state=SEED))
    train_df = pd.concat(parts).reset_index(drop=True)

    val_df = df[df.subset == "val"].reset_index(drop=True)
    # 退化评估子集：验证集分层抽 200 张
    cp = []
    for c in sorted(val_df.new_label_id.unique()):
        g = val_df[val_df.new_label_id == c]
        cp.append(g.sample(min(20, len(g)), random_state=SEED))
    corrupt_df = pd.concat(cp).reset_index(drop=True)

    print(f"训练子集 {len(train_df)} 张 | clean val {len(val_df)} 张 | corrupt val {len(corrupt_df)} 张")
    eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

    rows = []
    for name, (tf, desc) in make_transforms().items():
        print(f"\n===== {name}：{desc} =====")
        rows.append(run_one(name, tf, desc, args, train_df, val_df, corrupt_df, ds_full, keep, eval_tf))

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "data" / "augment_results.csv", index=False, encoding="utf-8-sig")
    print("\n==== 汇总 ====")
    print(res[["strategy", "clean_acc", "corrupt_acc", "drop"]].to_string(index=False))

    # 分组柱状图：同域 vs 退化
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    x = np.arange(len(res))
    w = 0.36
    ax.bar(x - w / 2, res.clean_acc, w, label="同域验证集", color="#4c78a8")
    ax.bar(x + w / 2, res.corrupt_acc, w, label="退化验证集", color="#e45756")
    for i, r in res.iterrows():
        ax.text(i - w / 2, r.clean_acc + 0.005, f"{r.clean_acc:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, r.corrupt_acc + 0.005, f"{r.corrupt_acc:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(res.strategy, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("准确率")
    ax.set_title("四种数据增强策略在同域与退化条件下的表现")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_augment.png", bbox_inches="tight")
    plt.close(fig)
    print(f"图：{FIG_DIR / 'fig_augment.png'}")


if __name__ == "__main__":
    main()