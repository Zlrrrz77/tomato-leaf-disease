# system/train_system.py
# 工程侧重：轻量化骨干对比实验
# 与根目录 baseline_train.py 的唯一区别：骨干网络可选，并额外统计参数量 / 模型体积 / 单张推理耗时
#
# 用法（在项目根目录运行）：
#   python system/train_system.py --backbone mobilenet_v3_small
#   python system/train_system.py --backbone resnet18
#   python system/train_system.py --backbone resnet50
#
# 每组结果会自动追加到 system/results.csv，最后直接抄进报告的四象限表

import argparse
import os
import time

import datasets
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def build_model(name, num_classes=10):
    """按名字构建骨干网络，返回 (model, 参数量M)"""
    if name == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V1")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="IMAGENET1K_V1")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"未知骨干: {name}")
    params_m = sum(p.numel() for p in m.parameters()) / 1e6
    return m, params_m


class TomatoDataset(Dataset):
    def __init__(self, df, ds_full, transform):
        self.df = df.reset_index(drop=True)
        self.ds = ds_full
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self.ds[int(row["local_index"])]["image"].convert("RGB")
        return self.transform(img), int(row["new_label_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenet_v3_small")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device} | 骨干: {args.backbone}")

    df = pd.read_csv("split.csv", encoding="utf-8-sig")
    ds_full = datasets.load_from_disk("./tomato_dataset")

    train_tf = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    loaders = {}
    for name, tf, shuffle in [("train", train_tf, True), ("val", eval_tf, False), ("test", eval_tf, False)]:
        sub = df[df["subset"] == name]
        loaders[name] = DataLoader(
            TomatoDataset(sub, ds_full, tf),
            batch_size=args.batch_size, shuffle=shuffle, num_workers=0,
            generator=torch.Generator().manual_seed(SEED),
        )

    model, params_m = build_model(args.backbone)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def evaluate(loader):
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(device)
                pred = torch.argmax(model(imgs), dim=1).cpu().numpy()
                y_pred.extend(pred)
                y_true.extend(labels.numpy())
        return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")

    best_acc = 0.0
    weight_path = f"system/{args.backbone}.pt"
    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for imgs, labels in loaders["train"]:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            opt.step()
            total += loss.item()
        va, vf = evaluate(loaders["val"])
        print(f"Epoch {ep+1:2d} | loss {total/len(loaders['train']):.4f} | val_acc {va:.4f} | val_macroF1 {vf:.4f}")
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), weight_path)

    model.load_state_dict(torch.load(weight_path, map_location=device))
    test_acc, test_f1 = evaluate(loaders["test"])

    # 模型体积（MB）
    size_mb = os.path.getsize(weight_path) / 1024 / 1024

    # 单张推理耗时（毫秒）：预热 10 次后测 50 次取均值
    model.eval()
    dummy = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        for _ in range(10):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_img = (time.time() - t0) / 50 * 1000

    print("\n==== 结果 ====")
    print(f"骨干         : {args.backbone}")
    print(f"Test Acc     : {test_acc:.4f}")
    print(f"Test MacroF1 : {test_f1:.4f}")
    print(f"参数量(M)    : {params_m:.2f}")
    print(f"权重体积(MB) : {size_mb:.2f}")
    print(f"单张耗时(ms) : {ms_per_img:.2f}")

    row = {
        "backbone": args.backbone,
        "test_acc": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "params_M": round(params_m, 2),
        "weight_MB": round(size_mb, 2),
        "ms_per_image": round(ms_per_img, 2),
        "device": str(device),
        "epochs": args.epochs,
    }
    csv_path = "system/results.csv"
    if os.path.exists(csv_path):
        pd.DataFrame([row]).to_csv(csv_path, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame([row]).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n已追加结果到 {csv_path}")


if __name__ == "__main__":
    main()
