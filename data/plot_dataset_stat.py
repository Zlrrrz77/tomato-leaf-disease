# plot_dataset_stat.py
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("split.csv",encoding="utf-8-sig")
counts = df.groupby(["subset","label_name"]).size().unstack(fill_value=0)

plt.rcParams["font.sans-serif"] = ["SimHei"]
counts.T.plot(kind="bar",figsize=(12,6))
plt.title("番茄数据集各子集类别样本数量分布")
plt.ylabel("样本数量")
plt.tight_layout()
plt.savefig("dataset_dist.png",dpi=200)
plt.show()
