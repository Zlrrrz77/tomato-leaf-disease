import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import datasets

# ✅ 完整仓库 ID
ds = datasets.load_dataset("Treelar/plant_village", split="train")

# 筛选标签包含 Tomato
tomato_ds = ds.filter(lambda x: "Tomato" in ds.features["label"].names[x["label"]])

print("番茄总样本数量：", len(tomato_ds))

tomato_ds.save_to_disk("./tomato_dataset")
print("数据集保存完成，路径： ./tomato_dataset")

from collections import Counter
label_names = ds.features["label"].names
cnt = Counter([label_names[i] for i in tomato_ds['label']])
for name, num in cnt.items():
    print(f"{name} : {num}")
