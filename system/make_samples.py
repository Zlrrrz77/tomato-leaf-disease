# system/make_samples.py
# 生成内置示例图库：每个类别抽 2 张，缩放到 320px 存入 system/samples/
#
# 目的：使用者无需自己准备图片，打开系统即可点选示例进行体验。
#
# 运行（在项目根目录）：
#   python system/make_samples.py
#
# 输出：system/samples/{类别id}_{序号}.jpg

import os

import datasets
import pandas as pd
from PIL import Image

SEED = 42
OUT_DIR = "system/samples"
PER_CLASS = 2
SIZE = 320
QUALITY = 82


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv("split.csv", encoding="utf-8-sig")
    test = df[df["subset"] == "test"]          # 用测试集，避免与训练样本重复
    ds = datasets.load_from_disk("./tomato_dataset")

    total = 0
    for lab, g in test.groupby("new_label_id"):
        picked = g.sample(min(PER_CLASS, len(g)), random_state=SEED)
        for i, (_, row) in enumerate(picked.iterrows(), 1):
            img = ds[int(row["local_index"])]["image"].convert("RGB")
            img = img.resize((SIZE, SIZE), Image.LANCZOS)
            path = os.path.join(OUT_DIR, f"{int(lab):02d}_{i}.jpg")
            img.save(path, "JPEG", quality=QUALITY, optimize=True)
            total += 1

    size = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR)) / 1024
    print(f"已生成 {total} 张示例图，目录 {OUT_DIR}，合计 {size:.0f} KB")


if __name__ == "__main__":
    main()
