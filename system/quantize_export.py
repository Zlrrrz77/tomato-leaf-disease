# system/quantize_export.py
# 工程侧重第二步：模型导出与量化
# 流程：加载训练好的权重 -> 导出 ONNX -> INT8 动态量化 -> 对比 精度 / 体积 / 单张耗时
#
# 用法（在项目根目录运行）：
#   python system/quantize_export.py --backbone mobilenet_v3_small
#
# 输出：
#   system/mobilenet_v3_small.onnx
#   system/mobilenet_v3_small_int8.pt
#   system/quant_report.csv

import argparse
import copy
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


def build_model(name, num_classes=10, pretrained=False):
    w = "IMAGENET1K_V1" if pretrained else None
    if name == "resnet18":
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"未知骨干: {name}")
    return m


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


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for imgs, labels in loader:
        pred = torch.argmax(model(imgs), dim=1).numpy()
        y_pred.extend(pred)
        y_true.extend(labels.numpy())
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def measure_latency(model, repeat=50):
    """单张 224x224 推理耗时（ms），预热 10 次后测 repeat 次取均值"""
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        t0 = time.time()
        for _ in range(repeat):
            model(x)
        return (time.time() - t0) / repeat * 1000


def size_mb(path):
    return os.path.getsize(path) / 1024 / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenet_v3_small")
    args = ap.parse_args()

    weight = f"system/{args.backbone}.pt"
    if not os.path.exists(weight):
        raise FileNotFoundError(f"找不到权重 {weight}，请先运行 system/train_system.py")

    df = pd.read_csv("split.csv", encoding="utf-8-sig")
    ds_full = datasets.load_from_disk("./tomato_dataset")
    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_loader = DataLoader(
        TomatoDataset(df[df["subset"] == "test"], ds_full, tf),
        batch_size=32, shuffle=False, num_workers=0,
    )

    # 1) FP32 原始模型
    fp32 = build_model(args.backbone)
    fp32.load_state_dict(torch.load(weight, map_location="cpu"))
    acc32, f1_32 = evaluate(fp32, test_loader)
    ms32 = measure_latency(fp32)
    print(f"[FP32]     acc {acc32:.4f} | macroF1 {f1_32:.4f} | {ms32:.2f} ms/张 | {size_mb(weight):.2f} MB")

    # 2) INT8 动态量化（对 Linear/Conv 权重做 8bit 量化，无需校准数据）
    int8 = torch.quantization.quantize_dynamic(
        copy.deepcopy(fp32), {nn.Linear, nn.Conv2d}, dtype=torch.qint8
    )
    torch.save(int8.state_dict(), f"system/{args.backbone}_int8.pt")
    acc8, f1_8 = evaluate(int8, test_loader)
    ms8 = measure_latency(int8)
    int8_path = f"system/{args.backbone}_int8.pt"
    print(f"[INT8动态] acc {acc8:.4f} | macroF1 {f1_8:.4f} | {ms8:.2f} ms/张 | {size_mb(int8_path):.2f} MB")

    # 3) 导出 ONNX（便于部署到其他运行时）
    onnx_path = f"system/{args.backbone}.onnx"
    try:
        torch.onnx.export(
            fp32, torch.randn(1, 3, 224, 224), onnx_path,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13,
        )
        print(f"[ONNX]     已导出 {onnx_path} | {size_mb(onnx_path):.2f} MB")
    except Exception as e:
        onnx_path = ""
        print(f"[ONNX]     导出失败（可忽略，不影响量化结论）: {e}")

    rows = [
        {"model": f"{args.backbone}-FP32", "acc": round(acc32, 4), "macro_f1": round(f1_32, 4),
         "ms_per_image": round(ms32, 2), "size_MB": round(size_mb(weight), 2)},
        {"model": f"{args.backbone}-INT8", "acc": round(acc8, 4), "macro_f1": round(f1_8, 4),
         "ms_per_image": round(ms8, 2), "size_MB": round(size_mb(int8_path), 2)},
    ]
    pd.DataFrame(rows).to_csv("system/quant_report.csv", index=False, encoding="utf-8-sig")
    print("\n已保存 system/quant_report.csv")
    print("精度损失: {:.2f}% | 体积压缩: {:.0f}%".format(
        (acc32 - acc8) * 100, (1 - size_mb(int8_path) / size_mb(weight)) * 100))


if __name__ == "__main__":
    main()
