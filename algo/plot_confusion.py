# plot_confusion.py
# 读取 baseline_confusion.csv，绘制混淆矩阵热力图（含行归一化百分比）
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

cm = pd.read_csv("baseline_confusion.csv", encoding="utf-8-sig")
cm = cm.drop(columns=[c for c in cm.columns if str(c).startswith("Unnamed")], errors="ignore")
cm = cm.values

# 类别名从 split.csv 里取（按 new_label_id 排序），保证和图一致
df = pd.read_csv("split.csv", encoding="utf-8-sig")
names = (
    df.drop_duplicates("new_label_id")
    .sort_values("new_label_id")["label_name"]
    .str.replace("Tomato___", "", regex=False)
    .tolist()
)

# 行归一化（每类的召回率视角）
cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

plt.figure(figsize=(9, 7.5))
sns.heatmap(
    cm_norm, annot=cm, fmt="d", cmap="Blues", cbar=True,
    xticklabels=names, yticklabels=names, annot_kws={"size": 9}, linewidths=0.5, linecolor="white"
)
plt.title("ResNet18 Baseline 混淆矩阵（数字为样本数，颜色为行归一化比例）", fontsize=12)
plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
print("已保存 confusion_matrix.png")
print("各类召回率：")
for n, r in zip(names, cm.diagonal() / cm.sum(axis=1).clip(min=1)):
    print(f"  {n:<40s} {r:.4f}")
