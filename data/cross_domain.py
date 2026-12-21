# data/cross_domain.py
# 数据侧（马）：跨域 / 退化鲁棒性测试
#
# 目的：PlantVillage 是实验室纯色背景、光照均匀的"理想域"，而真实田间照片是复杂背景 + 逆光 +
#       手抖 + 压缩。本脚本在测试集上人工施加五类退化，量化"精度随域偏移恶化"的曲线，
#       并统计拒识率（τ=0.6）是否随退化同步上升，为报告「泛化能力分析」一节提供实测证据。
#
# 用法（项目根目录）：
#   python data/cross_domain.py            # 每类抽 20 张，共 200 张
#   python data/cross_domain.py --per-class 40
#
# 产出：
#   data/robust_results.csv    各退化条件与各严重度的 acc / macro-F1 / 平均置信度 / 拒识率
#   data/figs/fig_robust.png   四联曲线图

import argparse
import io
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, f1_score

from dataset_utils import CLASS_NAMES_CN, ROOT, TomatoDataset, get_keep_index, load_raw, load_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = ROOT / "data" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAU = 0.6          # 与系统一致的拒识阈值

tf = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---------------- 退化算子（作用在 256×256 原图上，再送进模型） ----------------
def deg_light(img, level):
    """低光照：gamma 越大越暗，模拟阴天 / 傍晚拍摄"""
    g = [1.0, 1.6, 2.2, 3.0][level]
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return Image.fromarray((np.clip(arr ** g, 0, 1) * 255).astype(np.uint8))


def deg_blur(img, level):
    """失焦 / 手抖模糊"""
    r = [0.0, 1.5, 3.0, 5.0][level]
    return img if r == 0 else img.filter(ImageFilter.GaussianBlur(r))


def deg_jpeg(img, level):
    """高压缩比，模拟社交软件转发后的画质损失"""
    q = [95, 50, 25, 10][level]
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def deg_resolution(img, level):
    """低分辨率：模拟手机远距离拍摄后放大"""
    s = [256, 128, 64, 40][level]
    return img.resize((s, s), Image.BICUBIC).resize(img.size, Image.BICUBIC)


def deg_contrast(img, level):
    """低对比度 + 整体压暗：模拟逆光 / 灰蒙蒙的天气"""
    f = [1.0, 0.75, 0.55, 0.35][level]
    out = ImageEnhance.Contrast(img).enhance(f)
    return ImageEnhance.Brightness(out).enhance(0.85)


DEGRADATIONS = {
    "低光照": deg_light,
    "失焦模糊": deg_blur,
    "高压缩": deg_jpeg,
    "低分辨率": deg_resolution,
    "低对比度": deg_contrast,
}
LEVEL_NAMES = ["L0(原图)", "L1(轻)", "L2(中)", "L3(重)"]


def load_model(path=ROOT / "baseline_resnet18.pt"):
    m = models.resnet18(weights=None)
    m.fc = torch.nn.Linear(m.fc.in_features, 10)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


@torch.no_grad()
def evaluate_images(model, images, labels):
    """一批 PIL 图 -> (acc, macroF1, 平均置信度, 拒识率)"""
    if not images:
        return None
    batch = torch.stack([tf(im) for im in images])
    logits = model(batch)
    prob = torch.softmax(logits, dim=1)
    conf, pred = prob.max(dim=1)
    pred, conf = pred.numpy(), conf.numpy()
    y = np.asarray(labels)
    return (
        float(accuracy_score(y, pred)),
        float(f1_score(y, pred, average="macro")),
        float(conf.mean()),
        float((conf < TAU).mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=20, help="每类抽多少张测试集样本")
    args = ap.parse_args()

    df = load_split()
    test_df = df[df.subset == "test"]
    # 分层抽样，固定随机种子保证可复现
    # 注意：pandas 3.x 下 groupby.apply 会改变返回对象的列结构，这里显式逐类抽样后拼接
    parts = []
    for c in sorted(test_df.new_label_id.unique()):
        g = test_df[test_df.new_label_id == c]
        parts.append(g.sample(min(args.per_class, len(g)), random_state=42))
    picked = pd.concat(parts).reset_index(drop=True)
    print(f"测试集共 {len(test_df)} 张，抽样 {len(picked)} 张（每类 ≤{args.per_class}）")

    ds = TomatoDataset(picked, transform=None, ds=load_raw(), keep=get_keep_index())
    imgs, labels = [], []
    for i in range(len(ds)):
        im, y = ds[i]
        imgs.append(im)
        labels.append(y)
    print(f"已解码 {len(imgs)} 张图像")

    model = load_model()
    rows = []

    t0 = time.time()
    # 原图基线只评一次，作为所有退化曲线的共同起点（L0）
    acc0, f10, conf0, rej0 = evaluate_images(model, imgs, labels)
    print(f"{'原图基线':8s} {'L0(原图)':10s} acc {acc0:.4f}  conf {conf0:.3f}  拒识 {rej0:.1%}")
    rows.append({"degradation": "原图基线", "level": 0, "level_name": LEVEL_NAMES[0],
                 "n": len(imgs), "acc": round(acc0, 4), "macro_f1": round(f10, 4),
                 "mean_conf": round(conf0, 4), "reject_rate": round(rej0, 4)})

    for name, fn in DEGRADATIONS.items():
        for lv in range(1, 4):
            cur = [fn(im, lv) for im in imgs]
            acc, f1, conf, reject = evaluate_images(model, cur, labels)
            rows.append({
                "degradation": name,
                "level": lv,
                "level_name": LEVEL_NAMES[lv],
                "n": len(cur),
                "acc": round(acc, 4),
                "macro_f1": round(f1, 4),
                "mean_conf": round(conf, 4),
                "reject_rate": round(reject, 4),
            })
            print(f"{name:8s} {LEVEL_NAMES[lv]:10s} acc {acc:.4f}  conf {conf:.3f}  拒识 {reject:.1%}")
    print(f"总耗时 {time.time() - t0:.0f}s")

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "data" / "robust_results.csv", index=False, encoding="utf-8-sig")

    # 2×3 布局：五个退化各一张双轴曲线 + 一张跌幅汇总
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=200)
    axes = axes.ravel()
    order = ["低光照", "失焦模糊", "高压缩", "低分辨率", "低对比度"]
    base = res[res.degradation == "原图基线"]

    for ax, name in zip(axes, order):
        sub = pd.concat([base, res[res.degradation == name]]).sort_values("level")
        ax.plot(sub.level, sub.acc, "o-", color="#4c78a8", lw=2, label="准确率")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(sub.level)
        ax.set_xticklabels(sub.level_name, fontsize=8)
        ax.set_ylabel("测试准确率", color="#4c78a8")
        ax.tick_params(axis="y", labelcolor="#4c78a8")
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(sub.level, sub.reject_rate, "s--", color="#e45756", lw=1.6, label="拒识率")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("拒识率（τ=0.6）", color="#e45756")
        ax2.tick_params(axis="y", labelcolor="#e45756")
        ax.set_title(f"{name}退化")

    # 最后一格：各退化 L3 的精度与跌幅
    ax = axes[len(order)]
    names, accs = [], []
    for name in order:
        sub = res[res.degradation == name].sort_values("level")
        names.append(name)
        accs.append(float(sub.acc.iloc[-1]))
    bars = ax.barh(range(len(names)), accs, color="#f2a900", edgecolor="#b57d00")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("L3 最严重退化下的准确率")
    ax.set_title("最严重退化下的精度")
    for i, v in enumerate(accs):
        ax.text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=9)
    ax.grid(alpha=0.25, axis="x")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_robust.png", bbox_inches="tight")
    plt.close(fig)

    # 汇总：从原图到 L3 的精度跌幅
    base_acc = float(base.acc.iloc[0])
    print("\n==== 精度跌幅（原图 -> L3）====")
    for name in order:
        sub = res[res.degradation == name].sort_values("level")
        a3 = float(sub.acc.iloc[-1])
        print(f"  {name:6s} {base_acc:.4f} -> {a3:.4f}  跌 {(base_acc - a3) * 100:.2f} 个百分点")
    print(f"\n结果表：{ROOT / 'data' / 'robust_results.csv'}")
    print(f"曲线图：{FIG_DIR / 'fig_robust.png'}")


if __name__ == "__main__":
    main()