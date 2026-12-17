# system/app.py
# 工程侧重第三步：番茄叶片病害识别界面（Streamlit）
#
# 运行（在项目根目录）：
#   streamlit run system/app.py
#
# 功能：
#   1. 上传图片 -> 预测类别 + Top-3 置信度
#   2. 置信度低于阈值时输出“无法识别”（拒识，避免对非叶片图片瞎猜）
#   3. Grad-CAM 热力图，显示模型关注区域
#   4. 可选切换骨干（ResNet18 基线 / MobileNetV3 轻量）

import os

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

SEED = 42
torch.manual_seed(SEED)

BACKBONES = {
    "MobileNetV3-small（轻量，2.5M）": ("mobilenet_v3_small", "system/mobilenet_v3_small.pt"),
    "ResNet18（基线，11.2M）": ("resnet18", "baseline_resnet18.pt"),
}
THRESHOLD = 0.60  # 拒识阈值

TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_data
def load_class_names():
    df = pd.read_csv("split.csv", encoding="utf-8-sig")
    names = (df.drop_duplicates("new_label_id")
             .sort_values("new_label_id")["label_name"]
             .str.replace("Tomato___", "", regex=False).tolist())
    return names


def build_model(name, num_classes=10):
    if name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(name)
    return m


@st.cache_resource
def load_model(backbone, weight_path):
    if not os.path.exists(weight_path):
        return None
    m = build_model(backbone)
    m.load_state_dict(torch.load(weight_path, map_location="cpu"))
    m.eval()
    return m


def gradcam(model, img_tensor, backbone):
    """简易 Grad-CAM：取最后一个卷积层的梯度加权求和"""
    feats, grads = {}, {}

    target_layer = model.features[-1] if backbone.startswith("mobilenet") else model.layer4[-1]

    def fwd_hook(_, __, out):
        feats["v"] = out

    def bwd_hook(_, gin, gout):
        grads["v"] = gout[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    out = model(img_tensor)
    cls = out.argmax(dim=1)
    model.zero_grad()
    out[0, cls].backward()

    w = grads["v"].mean(dim=(2, 3), keepdim=True)
    cam = (w * feats["v"]).sum(dim=1, keepdim=True).relu()
    cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    h1.remove()
    h2.remove()
    return cam


def overlay(img, cam, alpha=0.4):
    """把热力图叠加到原图上"""
    import matplotlib.cm as cm
    img = img.convert("RGB").resize((224, 224))
    base = np.array(img).astype(np.float32) / 255
    heat = cm.jet(cam)[:, :, :3]
    out = (1 - alpha) * base + alpha * heat
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def main():
    st.set_page_config(page_title="番茄叶片病害识别", page_icon="🍅", layout="wide")
    st.title("🍅 番茄叶片病害智能识别系统")
    st.caption("神经网络与深度学习课程设计 · 马 / 夏侯 / 张")

    names = load_class_names()

    with st.sidebar:
        st.header("模型设置")
        choice = st.selectbox("选择模型", list(BACKBONES.keys()))
        backbone, weight_path = BACKBONES[choice]
        thr = st.slider("拒识阈值（低于此值判定为无法识别）", 0.3, 0.95, THRESHOLD, 0.05)
        show_cam = st.checkbox("显示 Grad-CAM 热力图", value=True)

    model = load_model(backbone, weight_path)
    if model is None:
        st.error(f"找不到权重文件 `{weight_path}`，请先运行对应的训练脚本。")
        st.stop()

    col1, col2 = st.columns([1, 1])
    with col1:
        up = st.file_uploader("上传叶片图片（jpg / png）", type=["jpg", "jpeg", "png"])
        if up:
            img = Image.open(up).convert("RGB")
            st.image(img, caption="输入图片", use_container_width=True)

    if not up:
        st.info("请上传一张番茄叶片图片开始识别。")
        return

    x = TRANSFORM(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]

    top_p, top_i = prob.topk(3)
    with col2:
        st.subheader("识别结果")
        if top_p[0].item() < thr:
            st.warning(f"⚠️ 无法识别（最高置信度仅 {top_p[0].item()*100:.1f}%，低于阈值 {thr*100:.0f}%）\n\n"
                       "可能原因：图片不是番茄叶片，或光照/角度差异过大。")
        else:
            st.success(f"**{names[top_i[0]]}**\n\n置信度 {top_p[0].item()*100:.1f}%")
        st.write("Top-3 候选：")
        for p, i in zip(top_p, top_i):
            st.progress(float(p), text=f"{names[i]} — {p.item()*100:.1f}%")

        if show_cam:
            st.write("模型关注区域（Grad-CAM）：")
            cam = gradcam(model, x.clone().requires_grad_(True), backbone)
            st.image(overlay(img, cam), caption="红色区域为模型判断依据", use_container_width=True)


if __name__ == "__main__":
    main()
