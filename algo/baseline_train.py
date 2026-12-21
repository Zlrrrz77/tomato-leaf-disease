# baseline_train.py
import torch
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset,DataLoader
import pandas as pd
import datasets
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备 {device}")

#读取划分文件
df_all = pd.read_csv("split.csv",encoding="utf-8-sig")
ds_full = datasets.load_from_disk("./tomato_dataset")

class TomatoDataset(Dataset):
    def __init__(self,df,transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self,idx):
        row = self.df.iloc[idx]
        img = ds_full[int(row["local_index"])]["image"].convert("RGB")
        label = int(row["new_label_id"])
        img = self.transform(img)
        return img,label

train_df = df_all[df_all["subset"]=="train"]
val_df = df_all[df_all["subset"]=="val"]
test_df = df_all[df_all["subset"]=="test"]

train_transform = T.Compose([
    T.Resize((224,224)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(15),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
])

val_test_transform = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
])

train_set = TomatoDataset(train_df,train_transform)
val_set = TomatoDataset(val_df,val_test_transform)
test_set = TomatoDataset(test_df,val_test_transform)

train_loader = DataLoader(train_set,batch_size=32,shuffle=True,num_workers=0)
val_loader = DataLoader(val_set,batch_size=32,shuffle=False,num_workers=0)
test_loader = DataLoader(test_set,batch_size=32,shuffle=False,num_workers=0)

num_classes = 10
model = models.resnet18(weights="IMAGENET1K_V1")
model.fc = torch.nn.Linear(model.fc.in_features,num_classes)
model.to(device)

criterion = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(),lr=1e-4)
EPOCHS =12

def eval_loader(loader):
    model.eval()
    all_pred=[]
    all_true=[]
    with torch.no_grad():
        for imgs,labels in loader:
            imgs,labels = imgs.to(device),labels.to(device)
            logits = model(imgs)
            pred = torch.argmax(logits,dim=1)
            all_pred.extend(pred.cpu().numpy())
            all_true.extend(labels.cpu().numpy())
    acc = accuracy_score(all_true,all_pred)
    macro_f1 = f1_score(all_true,all_pred,average="macro")
    return acc,macro_f1,all_true,all_pred

best_val_acc=0
for ep in range(EPOCHS):
    model.train()
    total_loss=0
    for imgs,labels in train_loader:
        imgs,labels = imgs.to(device),labels.to(device)
        opt.zero_grad()
        logits = model(imgs)
        loss = criterion(logits,labels)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    val_acc,val_f1,_,_ = eval_loader(val_loader)
    print(f"Epoch {ep+1:2d} | loss:{avg_loss:.4f} | val_acc:{val_acc:.4f} | val_macroF1:{val_f1:.4f}")
    if val_acc>best_val_acc:
        best_val_acc=val_acc
        torch.save(model.state_dict(),"baseline_resnet18.pt")

#加载最优权重跑测试集
model.load_state_dict(torch.load("baseline_resnet18.pt",map_location=device))
test_acc,test_f1,y_true,y_pred = eval_loader(test_loader)
print("\n==== Baseline测试集结果 ====")
print(f"Test Acc:{test_acc:.4f}")
print(f"Test Macro‑F1:{test_f1:.4f}")

#保存混淆矩阵csv
cm = confusion_matrix(y_true,y_pred)
pd.DataFrame(cm).to_csv("baseline_confusion.csv",index=False)
