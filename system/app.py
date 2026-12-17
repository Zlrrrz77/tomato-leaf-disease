# system/app.py
# 工程侧重：番茄叶片病害智能诊断系统（Streamlit）
#
# 功能模块：
#   1. 单张诊断：类别 + 置信度 + 不确定度 + 病情分级 + 防治建议 + Grad-CAM
#   2. 批量诊断：多图上传、汇总表、导出 CSV
#   3. 模型对比：ResNet18 与 MobileNetV3 并排推理，检测分歧
#   4. 病害图鉴：10 类的症状描述与防治要点
#
# 运行（在项目根目录）：
#   C:\Users\ZLR\.conda\envs\tomato\Scripts\streamlit.exe run system\app.py

import io
import os

import altair as alt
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
    "MobileNetV3-small｜轻量 2.5M": {
        "backbone": "mobilenet_v3_small",
        "weight": "system/mobilenet_v3_small.pt",
        "params": "1.53 M", "size": "5.96 MB", "latency": "15.5 ms", "acc": "99.17%",
    },
    "ResNet18｜基线 11.2M": {
        "backbone": "resnet18",
        "weight": "baseline_resnet18.pt",
        "params": "11.18 M", "size": "42.73 MB", "latency": "50.1 ms", "acc": "99.28%",
    },
}

DISEASE_INFO = {
    "healthy": {
        "cn": "健康叶片", "icon": "🌿", "type": "健康",
        "symptom": "叶色均匀深绿，叶面平整，无斑点、黄化或卷曲。",
        "control": ["保持通风与合理密度，避免叶面长期积水", "定期巡田，早发现早处理"],
    },
    "Bacterial_spot": {
        "cn": "细菌性斑点病", "icon": "🦠", "type": "细菌病害",
        "symptom": "叶片出现小而密集的黑褐色斑点，周围常有黄色晕圈，严重时斑点连片。",
        "control": ["清除病叶并带出田外销毁，避免雨水飞溅传播", "避免喷灌，改用滴灌降低叶面湿度", "轮作非茄科作物，减少土壤带菌"],
    },
    "Early_blight": {
        "cn": "早疫病", "icon": "🍂", "type": "真菌病害",
        "symptom": "下部老叶先发病，褐色病斑具同心轮纹（靶心状），周围黄化，逐步向上蔓延。",
        "control": ["及时摘除下部病叶，改善通风", "平衡施肥，避免偏施氮肥导致徒长", "发病初期可用保护性杀菌剂，注意安全间隔期"],
    },
    "Late_blight": {
        "cn": "晚疫病", "icon": "🌫️", "type": "真菌病害（卵菌）",
        "symptom": "叶缘出现灰绿色水浸状大斑，湿度大时叶背有白色霉层，扩展极快。",
        "control": ["低温高湿季节重点巡查，发现中心病株立即处理", "控制棚内湿度，避免叶面结露", "该病流行性强，需按当地植保部门方案用药"],
    },
    "Leaf_Mold": {
        "cn": "叶霉病", "icon": "🍄", "type": "真菌病害",
        "symptom": "叶正面出现淡黄斑，叶背对应位置长出灰褐色至橄榄色绒毛状霉层。",
        "control": ["加强通风、降低棚内湿度", "及时摘除病叶，避免密植", "注意叶背检查，正面症状易被忽略"],
    },
    "Septoria_leaf_spot": {
        "cn": "斑枯病", "icon": "⚪", "type": "真菌病害",
        "symptom": "小而圆的病斑，中心灰白、边缘深褐，常散布细小黑色分生孢子器。",
        "control": ["清除病残体，避免土壤带菌", "合理轮作，减少初侵染源", "雨后及时通风，降低叶面湿润时长"],
    },
    "Spider_mites Two-spotted_spider_mite": {
        "cn": "二斑叶螨（虫害）", "icon": "🕷️", "type": "虫害（非病害）",
        "symptom": "叶面出现密集黄白色小点，后期失绿发黄，叶背可见细小螨体与丝网。",
        "control": ["注意叶背检查，干旱高温时虫口上升快", "可释放捕食螨等天敌进行生物防治", "药剂需轮换使用，避免抗性"],
    },
    "Target_Spot": {
        "cn": "靶斑病", "icon": "🎯", "type": "真菌病害",
        "symptom": "病斑近圆形、具同心轮纹，边缘有明显黄色晕圈，形似靶心。",
        "control": ["清除病叶，减少再侵染", "避免高温高湿环境长期持续", "与早疫病症状相近，需结合叶背与发病部位判断"],
    },
    "Tomato_Yellow_Leaf_Curl_Virus": {
        "cn": "黄化曲叶病毒病", "icon": "🌀", "type": "病毒病害",
        "symptom": "新叶变小、向上卷曲、叶缘黄化，植株矮化，由烟粉虱传播。",
        "control": ["重点防治烟粉虱（传播媒介），设置防虫网", "及时拔除重病株，避免扩散", "病毒病无特效药，以预防与媒介控制为主"],
    },
    "Tomato_mosaic_virus": {
        "cn": "花叶病毒病", "icon": "🍁", "type": "病毒病害",
        "symptom": "叶面呈深浅绿相间的花叶斑驳，叶片皱缩畸形，生长受抑。",
        "control": ["种子消毒，操作工具与手部消毒避免汁液传播", "拔除病株，避免与烟草等作物邻作", "抗病品种是最有效的长期手段"],
    },
}

TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=ZCOOL+KuaiLe&display=swap');
.stApp {
    background:
      radial-gradient(circle at 12% 18%, rgba(255, 214, 165, .45), transparent 42%),
      radial-gradient(circle at 88% 12%, rgba(173, 216, 230, .40), transparent 40%),
      radial-gradient(circle at 74% 84%, rgba(198, 240, 200, .45), transparent 45%),
      linear-gradient(160deg, #fffdf8 0%, #f6fbf7 55%, #fdf6ff 100%);
    font-family: "Microsoft YaHei", "Noto Sans SC", sans-serif;
}
.hero-title {
    font-family: "ZCOOL KuaiLe", "KaiTi", "STKaiti", cursive;
    font-size: 40px; line-height: 1.25; color: #2f6b4f; margin: 4px 0 6px 0;
    text-shadow: 0 3px 0 rgba(255,255,255,.9), 0 6px 18px rgba(120,160,140,.18);
}
.hero-sub { color: #6b7f77; font-size: 14px; margin-bottom: 14px; }
.card {
    background: rgba(255,255,255,.78); border: 1px solid rgba(255,255,255,.9);
    border-radius: 22px; padding: 18px 22px;
    box-shadow: 0 10px 28px rgba(120,140,180,.13), inset 0 1px 0 rgba(255,255,255,.9);
    backdrop-filter: blur(7px); margin-bottom: 14px;
}
.chip {
    display: inline-block; padding: 4px 12px; margin: 0 6px 6px 0; border-radius: 999px;
    font-size: 12.5px; color: #3c6b57;
    background: linear-gradient(135deg, #e6f7ec, #fdf6e3);
    border: 1px solid rgba(140,200,170,.55);
}
.result-ok {
    border-radius: 24px; padding: 20px 22px;
    background: linear-gradient(140deg, #eafaf0 0%, #f7fff9 60%, #fffaf0 100%);
    border: 2px dashed rgba(120,190,150,.55);
    box-shadow: 0 12px 30px rgba(110,170,140,.16);
}
.result-warn {
    border-radius: 24px; padding: 20px 22px;
    background: linear-gradient(140deg, #fff4e6 0%, #fffdf6 70%);
    border: 2px dashed rgba(230,170,110,.6);
    box-shadow: 0 12px 30px rgba(220,170,110,.16);
}
.result-name { font-size: 28px; font-weight: 700; color: #276048; margin: 2px 0 6px; }
.result-conf { font-size: 12.5px; color: #5f7a70; letter-spacing: .3px; }
.mono { font-family: "Consolas", "JetBrains Mono", monospace; }
.metric-box {
    background: #ffffffcc; border-radius: 16px; padding: 10px 14px;
    border: 1px solid rgba(200,220,210,.9); text-align: center;
}
.metric-label { font-size: 11.5px; color: #7b8f87; letter-spacing: .6px; text-transform: uppercase; }
.metric-value { font-size: 18px; font-weight: 700; color: #2f6b4f; font-family: "Consolas", monospace; }
.dx-row { display:flex; gap:10px; margin-bottom:10px; }
.dx-item { flex:1; background:#ffffffb3; border-radius:14px; padding:8px 12px; border:1px solid #e8f1ea; }
.dx-k { font-size: 11px; color:#8ba199; }
.dx-v { font-size: 15px; color:#2f6b4f; font-weight:600; }
.tip-list { margin: 6px 0 0 0; padding-left: 18px; color: #4a6158; font-size: 13.5px; line-height: 1.9; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #f3fbf5 0%, #fdfaf2 100%); border-right: 1px solid #e6f0e9; }
.stButton > button, .stDownloadButton > button {
    border-radius: 999px; border: 1px solid #bfe3cd;
    background: linear-gradient(135deg, #d8f3dd, #fdf3d6); color: #2f6b4f; font-weight: 600;
}
.stProgress > div > div > div > div { background: linear-gradient(90deg, #7ed6a5, #f6d365); border-radius: 999px; }
[data-testid="stFileUploaderDropzone"] { border-radius: 20px; border: 2px dashed #bfe3cd; background: #fbfefb; }
h1, h2, h3 { color: #2f6b4f; }
footer, #MainMenu { visibility: hidden; }
</style>
"""


@st.cache_data
def load_class_names():
    df = pd.read_csv("split.csv", encoding="utf-8-sig")
    names = (df.drop_duplicates("new_label_id")
             .sort_values("new_label_id")["label_name"].tolist())
    return [n.replace("Tomato___", "") for n in names]


def info_of(en_name):
    return DISEASE_INFO.get(en_name, {"cn": en_name, "icon": "🍃", "type": "未知",
                                      "symptom": "暂无描述", "control": []})


@st.cache_data
def list_samples(folder="system/samples"):
    """读取内置示例图库：{类别id: [图片路径, ...]}"""
    if not os.path.isdir(folder):
        return {}
    out = {}
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        try:
            lab = int(f.split("_")[0])
        except ValueError:
            continue
        out.setdefault(lab, []).append(os.path.join(folder, f))
    return out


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


@st.cache_resource
def load_index(path="system/feature_index.npz"):
    """训练集特征库（由 build_index.py 生成）"""
    if not os.path.exists(path):
        return None
    z = np.load(path)
    return {"feats": z["feats"], "labels": z["labels"], "thumbs": z["thumbs"]}


@torch.no_grad()
def embed(model, img):
    """取全局平均池化特征并 L2 归一化，与建库时一致"""
    x = TRANSFORM(img).unsqueeze(0)
    f = model.avgpool(model.features(x))
    v = torch.flatten(f, 1)[0].numpy().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def retrieve(model, img, index, k=4):
    """余弦相似度近邻检索，返回 [(缩略图, 相似度, 类别id), ...]"""
    v = embed(model, img)
    sims = index["feats"] @ v
    order = np.argsort(-sims)[:k]
    return [(index["thumbs"][i], float(sims[i]), int(index["labels"][i])) for i in order]


# ---------------- 分析工具 ----------------

def predict(model, img):
    """返回 (概率向量, top3概率, top3索引)"""
    x = TRANSFORM(img).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0]
    top_p, top_i = prob.topk(3)
    return prob, top_p, top_i


def uncertainty(prob):
    """归一化熵：0 = 完全确定，1 = 均匀分布（最大不确定）"""
    p = prob.clamp_min(1e-12)
    h = -(p * p.log()).sum().item()
    return h / np.log(len(p))


def severity(img):
    """基于颜色阈值的病斑面积占比估计（近似指标，非像素级分割）"""
    arr = np.array(img.convert("RGB").resize((224, 224))).astype(np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    leaf = (g > 45) & (g > r * 0.92) & (g > b * 0.95)          # 绿色组织
    brown = (r > 65) & (r - b > 28) & (g < r)                    # 褐/黄病斑
    dark = (r < 70) & (g < 70) & (b < 70)                        # 黑褐坏死
    lesion = (brown | dark) & ~(leaf & (g > r + 18))
    total = leaf.sum() + lesion.sum()
    ratio = float(lesion.sum()) / max(total, 1)
    ratio = min(ratio, 0.95)
    if ratio < 0.05:
        grade, tone = "轻度", "🟢"
    elif ratio < 0.15:
        grade, tone = "中度", "🟡"
    else:
        grade, tone = "重度", "🔴"
    return ratio, grade, tone


def gradcam(model, img_tensor, backbone):
    feats, grads = {}, {}
    target = model.features[-1] if backbone.startswith("mobilenet") else model.layer4[-1]
    h1 = target.register_forward_hook(lambda _, __, out: feats.__setitem__("v", out))
    h2 = target.register_full_backward_hook(lambda _, gin, gout: grads.__setitem__("v", gout[0]))
    out = model(img_tensor)
    cls = out.argmax(dim=1)
    model.zero_grad()
    out[0, cls].backward()
    w = grads["v"].mean(dim=(2, 3), keepdim=True)
    cam = (w * feats["v"]).sum(dim=1, keepdim=True).relu()
    cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove()
    return cam


def overlay(img, cam, alpha=0.42):
    import matplotlib.cm as cm
    base = np.array(img.convert("RGB").resize((224, 224))).astype(np.float32) / 255
    heat = cm.turbo(cam)[:, :, :3]
    return Image.fromarray((np.clip((1 - alpha) * base + alpha * heat, 0, 1) * 255).astype(np.uint8))


def top3_chart(top_p, top_i, names):
    df = pd.DataFrame({
        "类别": [info_of(names[i])["cn"] for i in top_i],
        "概率": [float(p) * 100 for p in top_p],
    })
    base = alt.Chart(df).mark_bar(cornerRadiusEnd=8, height=22).encode(
        x=alt.X("概率:Q", scale=alt.Scale(domain=[0, 100]), title="置信度 (%)"),
        y=alt.Y("类别:N", sort="-x", title=None),
        color=alt.Color("概率:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
        tooltip=["类别", alt.Tooltip("概率:Q", format=".2f")],
    )
    return base.properties(height=170)


def dx_card(en_name, conf, ent, ratio, grade, tone, thr):
    """诊断小卡：类别 + 四个量化指标"""
    d = info_of(en_name)
    return f"""
    <div class="result-ok">
      <div class="result-conf">DIAGNOSIS · Top-1</div>
      <div class="result-name">{d['icon']} {d['cn']}</div>
      <div class="result-conf">{d['type']} ｜ 置信度 <b class="mono">{conf*100:.2f}%</b> ｜ 拒识阈值 τ=<span class="mono">{thr*100:.0f}%</span></div>
      <div class="dx-row" style="margin-top:14px">
        <div class="dx-item"><div class="dx-k">不确定度 H(p)/lnN</div><div class="dx-v mono">{ent:.3f}</div></div>
        <div class="dx-item"><div class="dx-k">病斑面积占比</div><div class="dx-v mono">{ratio*100:.1f}%</div></div>
        <div class="dx-item"><div class="dx-k">病情分级</div><div class="dx-v">{tone} {grade}</div></div>
      </div>
    </div>"""


def reject_card(best_conf, ent, thr):
    return f"""
    <div class="result-warn">
      <div class="result-conf">SYSTEM VERDICT · 拒识</div>
      <div class="result-name">🤔 无法识别</div>
      <div style="color:#8a6b45;font-size:13.5px;line-height:1.9">
        最高置信度 <b class="mono">{best_conf*100:.2f}%</b> 低于阈值 <b class="mono">τ={thr*100:.0f}%</b>，
        且不确定度 <b class="mono">{ent:.3f}</b> 偏高。<br>
        可能原因：不是番茄叶片 / 光照角度差异过大 / 叶片不完整或模糊。
      </div>
    </div>"""


# ---------------- 页面 ----------------

def page_single(model, cfg, names, thr, show_cam):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 🌱 第一步 · 给系统一片叶子")
    src = st.radio("图片来源", ["📤 上传自己的图片", "🖼️ 从示例图库挑选"],
                   horizontal=True, label_visibility="collapsed")

    img = None
    if src.startswith("📤"):
        up = st.file_uploader("支持 jpg / png，建议叶片占画面 1/3 以上",
                              type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if up is not None:
            img = Image.open(up).convert("RGB")
    else:
        samples = list_samples()
        if not samples:
            st.warning("示例图库为空，请先运行 `python system/make_samples.py` 生成。")
        else:
            labs = sorted(samples.keys())
            c1, c2 = st.columns([1, 1])
            with c1:
                lab = st.selectbox("选择病害类别", labs,
                                   format_func=lambda i: f"{info_of(names[i])['icon']} {info_of(names[i])['cn']}")
            files = samples[lab]
            with c2:
                pick = st.radio("选择样本", list(range(len(files))),
                                format_func=lambda i: f"样本 {i+1}", horizontal=True)
            thumbs = st.columns(len(files))
            for col, f in zip(thumbs, files):
                with col:
                    st.image(f, use_container_width=True)
            img = Image.open(files[pick]).convert("RGB")
            st.caption(f"当前选用：{info_of(names[lab])['cn']} 的第 {pick+1} 张示例。"
                       "该图的真实类别已知，可用来验证系统是否判对。")
    st.markdown("</div>", unsafe_allow_html=True)

    if img is None:
        st.info("💡 上传后可获得：病害类别、置信度、不确定度、病情分级、防治建议、相似病例与模型关注区域。")
        return
    prob, top_p, top_i = predict(model, img)
    best = top_i[0].item()
    conf = float(top_p[0])
    ent = uncertainty(prob)
    ratio, grade, tone = severity(img)

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 🔍 影像与判据")
        st.image(img, caption="输入图像", use_container_width=True)
        if show_cam:
            x = TRANSFORM(img).unsqueeze(0).clone().requires_grad_(True)
            st.image(overlay(img, gradcam(model, x, cfg["backbone"])),
                     caption="Grad-CAM：暖色区域为判据来源", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        if conf < thr:
            st.markdown(reject_card(conf, ent, thr), unsafe_allow_html=True)
            st.caption("低于阈值时不输出诊断结论，避免对非目标图像给出误导性判断。")
        else:
            st.markdown(dx_card(names[best], conf, ent, ratio, grade, tone, thr), unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**Top-3 候选分布**")
        st.altair_chart(top3_chart(top_p, top_i, names), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if conf >= thr:
            d = info_of(names[best])
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f"#### 📋 诊断与处置建议")
            st.markdown(f"**典型症状**：{d['symptom']}")
            if d["control"]:
                tips = "".join(f"<li>{c}</li>" for c in d["control"])
                st.markdown(f'<ul class="tip-list">{tips}</ul>', unsafe_allow_html=True)
            st.caption("以上为教学演示用的通用防治要点，实际用药请遵循当地植保部门指导。")
            st.markdown("</div>", unsafe_allow_html=True)

    # ---------- 相似病例参照 ----------
    if cfg["backbone"] != "mobilenet_v3_small":
        return
    index = load_index()
    if index is None:
        return
    refs = retrieve(model, img, index, k=4)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 🔎 相似病例参照")
    st.caption("在训练集中检索特征最接近的 4 张叶片（余弦相似度），供人工复核；"
               "若参考病例的类别与预测结果一致，说明该判断有历史病例支撑。")
    cols = st.columns(4, gap="small")
    same = 0
    for col, (thumb, sim, lab) in zip(cols, refs):
        d = info_of(names[lab])
        hit = (lab == best)
        same += int(hit)
        with col:
            st.image(thumb, use_container_width=True)
            st.markdown(
                f"<div style='text-align:center;font-size:12.5px;color:#4b665c'>"
                f"{d['icon']} {d['cn']}<br>"
                f"<span class='mono' style='color:#7b8f87'>sim {sim:.3f}</span>"
                f"{'　<b style=color:#2f6b4f>✔ 同类</b>' if hit else ''}</div>",
                unsafe_allow_html=True)

    if conf >= thr:
        st.markdown(
            f"<div style='margin-top:8px;font-size:13px;color:#4b665c'>"
            f"4 张参考病例中 <b class='mono'>{same}</b> 张与预测类别一致（命中率 {same/len(refs)*100:.0f}%）。</div>",
            unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_batch(model, cfg, names, thr):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 📦 批量诊断")
    ups = st.file_uploader("一次可上传多张叶片图像", type=["jpg", "jpeg", "png"],
                           accept_multiple_files=True, label_visibility="collapsed")
    st.markdown("</div>", unsafe_allow_html=True)
    if not ups:
        st.info("💡 适合演示“一次巡察一整行作物”：上传整批图片，得到汇总表并导出 CSV。")
        return

    rows = []
    prog = st.progress(0.0, text="诊断中…")
    for k, f in enumerate(ups, 1):
        img = Image.open(f).convert("RGB")
        prob, top_p, top_i = predict(model, img)
        conf = float(top_p[0])
        ent = uncertainty(prob)
        ratio, grade, tone = severity(img)
        ok = conf >= thr
        rows.append({
            "文件": f.name,
            "诊断结果": info_of(names[top_i[0].item()])["cn"] if ok else "无法识别",
            "置信度": round(conf * 100, 2),
            "不确定度": round(ent, 3),
            "病斑占比(%)": round(ratio * 100, 1),
            "病情分级": grade if ok else "-",
            "第二候选": info_of(names[top_i[1].item()])["cn"],
        })
        prog.progress(k / len(ups), text=f"诊断中… {k}/{len(ups)}")
    prog.empty()

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    valid = df[df["诊断结果"] != "无法识别"]
    c1.metric("图片数", len(df))
    c2.metric("有效诊断", len(valid))
    c3.metric("平均置信度", f"{valid['置信度'].mean():.2f}%" if len(valid) else "—")

    if len(valid):
        dist = valid["诊断结果"].value_counts().reset_index()
        dist.columns = ["类别", "数量"]
        st.altair_chart(
            alt.Chart(dist).mark_arc(innerRadius=55).encode(
                theta="数量:Q", color=alt.Color("类别:N", legend=alt.Legend(title=None)),
                tooltip=["类别", "数量"]
            ).properties(height=260), use_container_width=True)

    buf = io.StringIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    st.download_button("⬇️ 导出诊断表（CSV）", buf.getvalue().encode("utf-8-sig"),
                       file_name="番茄叶片批量诊断结果.csv", mime="text/csv")


def page_compare(models_map, names, thr):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### ⚖️ 双模型对比")
    st.caption("同一张图分别交给基线 ResNet18 与轻量化 MobileNetV3，观察轻量化带来的精度差异。")
    up = st.file_uploader("上传一张叶片图像", type=["jpg", "jpeg", "png"],
                          key="cmp", label_visibility="collapsed")
    st.markdown("</div>", unsafe_allow_html=True)
    if not up:
        return

    img = Image.open(up).convert("RGB")
    st.image(img, caption="输入图像", width=320)

    results, cols = {}, st.columns(2, gap="large")
    for col, (label, (m, c)) in zip(cols, models_map.items()):
        with col:
            prob, top_p, top_i = predict(m, img)
            best = top_i[0].item()
            conf = float(top_p[0])
            results[label] = names[best]
            st.markdown(f"**{label}**")
            st.markdown(
                f"""<div class="result-ok" style="padding:14px 16px">
                <div class="result-conf">Top-1</div>
                <div class="result-name" style="font-size:22px">{info_of(names[best])['icon']} {info_of(names[best])['cn']}</div>
                <div class="result-conf">置信度 <b class="mono">{conf*100:.2f}%</b> ｜ 不确定度 <span class="mono">{uncertainty(prob):.3f}</span></div>
                </div>""", unsafe_allow_html=True)
            st.progress(min(conf, 1.0), text=f"{info_of(names[best])['cn']} {conf*100:.1f}%")

    labels = list(results.keys())
    if results[labels[0]] == results[labels[1]]:
        st.success(f"✅ 两个模型判断一致：{info_of(results[labels[0]])['cn']}")
    else:
        st.warning(
            f"⚠️ **模型分歧**：{labels[0]} 判为「{info_of(results[labels[0]])['cn']}」，"
            f"{labels[1]} 判为「{info_of(results[labels[1]])['cn']}」。\n\n"
            "这类样本通常处于决策边界附近，可用于分析轻量化造成的精度损失集中在哪类病害上。"
        )


def page_gallery(names):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 📖 番茄叶片图鉴")
    st.caption("按类别整理症状与防治要点，可作为诊断结果的人工复核参照。")
    st.markdown("</div>", unsafe_allow_html=True)

    samples = list_samples()
    for idx, n in enumerate(names):
        d = info_of(n)
        with st.expander(f"{d['icon']} {d['cn']} ｜ {d['type']}"):
            if idx in samples:
                cols = st.columns(len(samples[idx]))
                for col, f in zip(cols, samples[idx]):
                    with col:
                        st.image(f, caption="示例", use_container_width=True)
            st.markdown(f"**典型症状**：{d['symptom']}")
            if d["control"]:
                st.markdown("**防治要点**：")
                for c in d["control"]:
                    st.markdown(f"- {c}")
            st.caption(f"类别标识：`{n}`")


def page_feedback():
    """留言板：收集使用者对系统的建议，追加写入本地 CSV"""
    path = "system/feedback.csv"
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 💬 留言板")
    st.caption("任何使用建议、发现的问题，或希望增加的功能，都可以写在这里。"
               "留言保存在本地 `system/feedback.csv`，不上传云端。")

    with st.form("feedback_form", clear_on_submit=True):
        c1, c2 = st.columns([1, 2])
        with c1:
            name = st.text_input("昵称（可留空）", max_chars=20, placeholder="匿名同学")
        with c2:
            rating = st.slider("整体评价", 1, 5, 4, help="1 星 = 待改进，5 星 = 很好用")
        msg = st.text_area("建议内容", max_chars=300, height=110,
                           placeholder="例如：希望支持一次上传整个文件夹；病害名称能否显示拉丁学名……")
        submitted = st.form_submit_button("提交留言")

    if submitted:
        if not msg.strip():
            st.warning("留言内容不能为空。")
        else:
            import datetime
            row = {
                "时间": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "昵称": (name.strip() or "匿名同学")[:20],
                "评分": rating,
                "留言": msg.strip().replace("\n", " ")[:300],
            }
            if os.path.exists(path):
                pd.DataFrame([row]).to_csv(path, mode="a", header=False, index=False, encoding="utf-8-sig")
            else:
                pd.DataFrame([row]).to_csv(path, index=False, encoding="utf-8-sig")
            st.success("感谢反馈！你的留言已记录 🌱")
    st.markdown("</div>", unsafe_allow_html=True)

    if os.path.exists(path):
        df = pd.read_csv(path, encoding="utf-8-sig")
        if len(df):
            avg = df["评分"].mean()
            c1, c2 = st.columns(2)
            c1.metric("已有留言", len(df))
            c2.metric("平均评分", f"{avg:.1f} / 5")
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**最近的留言**")
            for _, r in df.tail(10).iloc[::-1].iterrows():
                stars = "⭐" * int(r["评分"])
                st.markdown(
                    f"<div style='padding:10px 12px;border-left:3px solid #bfe3cd;"
                    f"background:#ffffffb3;border-radius:10px;margin-bottom:8px'>"
                    f"<span style='color:#2f6b4f;font-weight:600'>{r['昵称']}</span> "
                    f"<span style='color:#c9a227'>{stars}</span> "
                    f"<span class='mono' style='color:#93a49c;font-size:11.5px'>{r['时间']}</span>"
                    f"<div style='color:#4a6158;font-size:13.5px;margin-top:4px'>{r['留言']}</div></div>",
                    unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="番茄叶片病害诊断", page_icon="🍅", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    names = load_class_names()

    with st.sidebar:
        st.markdown("### 🍅 控制面板")
        choice = st.selectbox("模型内核", list(BACKBONES.keys()))
        cfg = BACKBONES[choice]
        thr = st.slider("拒识阈值 τ", 0.30, 0.95, 0.60, 0.05,
                        help="最高置信度低于该值时输出“无法识别”")
        show_cam = st.checkbox("显示 Grad-CAM 热力图", value=True)
        st.divider()
        st.markdown("#### 模型画像")
        st.markdown(
            f"""<div class="metric-box" style="margin-bottom:8px">
            <div class="metric-label">params</div><div class="metric-value">{cfg['params']}</div></div>
            <div class="metric-box" style="margin-bottom:8px">
            <div class="metric-label">size</div><div class="metric-value">{cfg['size']}</div></div>
            <div class="metric-box" style="margin-bottom:8px">
            <div class="metric-label">latency / img</div><div class="metric-value">{cfg['latency']}</div></div>
            <div class="metric-box">
            <div class="metric-label">test acc</div><div class="metric-value">{cfg['acc']}</div></div>""",
            unsafe_allow_html=True)
        st.divider()
        st.caption("课程设计 · 小组：马 / 夏侯 / 张")

    st.markdown('<div class="hero-title">🍅 番茄叶片病害智能诊断 · 小温室</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">上传叶片照片，得到类别、可信度、病情分级与处置建议；看不清的地方，我们把模型的目光标给你看。</div>',
        unsafe_allow_html=True)
    st.markdown(
        """<div style="margin-bottom:6px">
        <span class="chip">🧠 ResNet18 / MobileNetV3</span>
        <span class="chip">🔟 番茄 10 类</span>
        <span class="chip">📊 测试集 1,815 张</span>
        <span class="chip">🔥 Grad-CAM 可解释</span>
        <span class="chip">🛡️ 置信度 + 熵 双重拒识</span>
        <span class="chip">📋 防治建议库</span>
        </div>""", unsafe_allow_html=True)

    model = load_model(cfg["backbone"], cfg["weight"])
    if model is None:
        st.error(f"找不到权重 `{cfg['weight']}`，请先运行训练脚本。")
        st.stop()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🔬 单张诊断", "📦 批量诊断", "⚖️ 模型对比", "📖 病害图鉴", "💬 留言板"])
    with tab1:
        page_single(model, cfg, names, thr, show_cam)
    with tab2:
        page_batch(model, cfg, names, thr)
    with tab3:
        m2 = load_model("resnet18", "baseline_resnet18.pt")
        m1 = load_model("mobilenet_v3_small", "system/mobilenet_v3_small.pt")
        if m1 is None or m2 is None:
            st.warning("对比功能需要两个权重文件都在，请先分别训练。")
        else:
            page_compare({
                "MobileNetV3-small（轻量）": (m1, BACKBONES["MobileNetV3-small｜轻量 2.5M"]),
                "ResNet18（基线）": (m2, BACKBONES["ResNet18｜基线 11.2M"]),
            }, names, thr)
    with tab4:
        page_gallery(names)
    with tab5:
        page_feedback()

    st.caption("课程设计 · 《神经网络与深度学习》 · 组员：马（数据）/ 夏侯（算法）/ 张（工程）")


if __name__ == "__main__":
    main()
