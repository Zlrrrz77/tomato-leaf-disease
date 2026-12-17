# data_split.py
import datasets
import pandas as pd
import imagehash
from PIL import Image
from collections import defaultdict
from sklearn.model_selection import train_test_split

SEED = 42

#读取刚才下载好的番茄数据集
ds = datasets.load_from_disk("./tomato_dataset")

#感知哈希去重
hash_set = set()
keep_index = []
for idx,item in enumerate(ds):
    img:Image.Image = item["image"]
    h = imagehash.phash(img)
    if h not in hash_set:
        hash_set.add(h)
        keep_index.append(idx)

ds_clean = ds.select(keep_index)
print(f"原始番茄样本:{len(ds)}，去重后:{len(ds_clean)}")

# ============ 新增：标签重映射 原始label --> 0~9 ============
old_label_list = sorted(list(set(ds_clean["label"])))
label_map = {old_lab: new_idx for new_idx, old_lab in enumerate(old_label_list)}
print("标签映射表(旧编号→新编号):")
for old,new in label_map.items():
    print(f"{old} --> {new} : {ds.features['label'].names[old]}")

labels_all_old = ds_clean["label"]
# 转为新0‑9标签，用于分层划分
labels_all = [label_map[lab] for lab in labels_all_old]
img_paths = list(range(len(ds_clean)))

# 分层划分  train 0.8 val 0.1 test 0.1
train_idx, temp_idx, train_y, temp_y = train_test_split(
    img_paths,labels_all,test_size=0.2,stratify=labels_all,random_state=SEED
)
val_idx,test_idx,val_y,test_y = train_test_split(
    temp_idx,temp_y,test_size=0.5,stratify=temp_y,random_state=SEED
)

def get_df(subset_idx,subset_name):
    rows=[]
    for i in subset_idx:
        item = ds_clean[i]
        old_label = item["label"]
        new_label = label_map[old_label]
        rows.append({
            "subset":subset_name,
            "local_index":i,
            "old_label_id": old_label,
            "new_label_id": new_label,   # 使用这个0‑9作为训练标签！！
            "label_name":ds.features["label"].names[old_label]
        })
    return pd.DataFrame(rows)

df_train = get_df(train_idx,"train")
df_val = get_df(val_idx,"val")
df_test = get_df(test_idx,"test")

df_all = pd.concat([df_train,df_val,df_test])
df_all.to_csv("split.csv",index=False,encoding="utf-8-sig")
print("划分完成，输出 split.csv")
print(df_all["subset"].value_counts())
print(f"一共 {len(old_label_list)} 个番茄类别，新标签范围 0 ~ {len(old_label_list)-1}")
