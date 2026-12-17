# system/build_index.py
# 相似病例检索：为训练集建立特征库（供界面做“最近邻参考病例”）
#
# 做法：
#   1. 从 split.csv 的 train 子集里，每类随机抽 N 张（默认 60 张，共约 600 张）
#   2. 用 MobileNetV3-small 的全局平均池化特征（576 维）作为图像描述子
#   3. 特征 L2 归一化后，用余弦相似度做近邻检索
#   4. 同时保存 112×112 缩略图，界面展示时不必再读取整个数据集
#
# 运行（在项目根目录）：
#   python system/build_index.py             # 默认每类 60 张
#   python system/build_index.py --per-class 80
#
# 输出：system/feature_index.npz（该文件较大，已加入 .gitignore，需要本地生成）

import argparse
import os

import datasets
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

TF = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_feature_extractor(weight_path):
    """返回去掉分类头的 MobileNetV3-small"""
    net = models.mobilenet_v3_small(weights=None)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 10)
    net.load_state_dict(torch.load(weight_path, map_location="cpu"))
    net.eval()
    return net


@torch.no_grad()
def extract(net, pil_img):
    x = TF(pil_img).unsqueeze(0)
    feats = net.features(x)          # [1, 576, 7, 7]
    feats = net.avgpool(feats)       # [1, 576, 1, 1]
    v = torch.flatten(feats, 1)[0].numpy().astype(np.float32)
    v /= (np.linalg.norm(v) + 1e-8)  # L2 归一化，内积即余弦相似度
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--weight", default="system/mobilenet_v3_small.pt")
    args = ap.parse_args()

    if not os.path.exists(args.weight):
        raise FileNotFoundError(f"缺少权重 {args.weight}，请先训练 MobileNetV3")

    df = pd.read_csv("split.csv", encoding="utf-8-sig")
    train = df[df["subset"] == "train"]
    ds = datasets.load_from_disk("./tomato_dataset")
    net = build_feature_extractor(args.weight)

    parts = [g.sample(min(args.per_class, len(g)), random_state=SEED)
             for _, g in train.groupby("new_label_id")]
    picked = pd.concat(parts).sort_values("new_label_id")

    feats, labels, thumbs, idx = [], [], [], []
    for k, (_, row) in enumerate(picked.iterrows(), 1):
        img = ds[int(row["local_index"])]["image"].convert("RGB")
        feats.append(extract(net, img))
        labels.append(int(row["new_label_id"]))
        thumbs.append(np.array(img.resize((112, 112))).astype(np.uint8))
        idx.append(int(row["local_index"]))
        if k % 100 == 0:
            print(f"  已处理 {k}/{len(picked)}")

    np.savez_compressed(
        "system/feature_index.npz",
        feats=np.vstack(feats),
        labels=np.array(labels, dtype=np.int64),
        thumbs=np.stack(thumbs),
        local_index=np.array(idx, dtype=np.int64),
    )

    size = os.path.getsize("system/feature_index.npz") / 1024 / 1024
    print(f"\n特征库已保存 system/feature_index.npz")
    print(f"样本数 {len(feats)} ｜ 特征维度 {feats[0].shape[0]} ｜ 体积 {size:.1f} MB")
    print("每类抽样数：", dict(pd.Series(labels).value_counts().sort_index()))


if __name__ == "__main__":
    main()
