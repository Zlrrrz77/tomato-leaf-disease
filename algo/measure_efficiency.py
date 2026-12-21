# -*- coding: utf-8 -*-
"""算法侧效率实测：参数量 / FLOPs / 量化参数位宽构成 / 算子级耗时占比

运行：python system/measure_efficiency.py
输出：system/efficiency_measured.json + 控制台报告
"""
import copy
import json
import os
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torchvision.models as models
from torch.profiler import ProfilerActivity, profile
from torch.utils.flop_counter import FlopCounterMode

NUM_CLASSES = 10
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W_RES = os.path.join(ROOT, "baseline_resnet18.pt")
W_MV3 = os.path.join(ROOT, "system", "mobilenet_v3_small.pt")
W_INT8 = os.path.join(ROOT, "system", "mobilenet_v3_small_int8.pt")


def build(name):
    if name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    else:
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NUM_CLASSES)
    return m


def load(name, path):
    m = build(name)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


def count_params(m):
    total = sum(p.numel() for p in m.parameters())
    # 逐层分解，便于说明容量分布
    detail = {}
    for n, mod in m.named_children():
        k = sum(p.numel() for p in mod.parameters())
        if k:
            detail[n] = k
    return total, detail


def flops_of(m, tag):
    """按 224x224 单张输入统计乘加次数（FLOPs）"""
    x = torch.randn(1, 3, 224, 224)
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
        m(x)
    total = fc.get_total_flops()
    counts = fc.get_flop_counts()          # {顶层模块名: {算子名: flops}}
    per_mod = {}
    for top, sub in counts.items():
        per_mod[str(top)] = sum(sub.values())
    print(f"[FLOPs] {tag}: {total / 1e9:.4f} GFLOPs")
    return total, per_mod


def latency(m, repeat=50, warmup=10):
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        t0 = time.perf_counter()
        for _ in range(repeat):
            m(x)
        return (time.perf_counter() - t0) / repeat * 1000


def dtype_breakdown(sd):
    """统计 state_dict 里各 dtype 的元素数与占用字节"""
    stat = defaultdict(lambda: {"numel": 0, "bytes": 0, "tensors": 0})
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        d = str(v.dtype).replace("torch.", "")
        nbytes = v.numel() * v.element_size()
        stat[d]["numel"] += v.numel()
        stat[d]["bytes"] += nbytes
        stat[d]["tensors"] += 1
    return dict(stat)


def quant_byte_breakdown(qsd):
    """量化 state_dict：按真实 dtype 归类统计元素数与字节"""
    stat = defaultdict(lambda: {"numel": 0, "bytes": 0, "tensors": 0})
    for k, v in qsd.items():
        if not torch.is_tensor(v):
            continue
        d = str(v.dtype).replace("torch.", "")
        stat[d]["numel"] += v.numel()
        stat[d]["bytes"] += v.numel() * v.element_size()
        stat[d]["tensors"] += 1
    return {k: dict(v) for k, v in stat.items()}


def module_kinds(m):
    """统计被替换成量化实现的模块数量 vs 仍为浮点的同类模块"""
    kinds = defaultdict(int)
    for _, mod in m.named_modules():
        n = type(mod).__name__
        if n in ("Linear", "Conv2d", "quantized.dynamic.Linear", "QuantizedLinear",
                 "LinearReLU", "Conv2dPackedParamsBase") or "quantized" in type(mod).__module__:
            kinds[n] += 1
    return dict(kinds)


def profile_ops(m, tag, n_iter=30):
    """算子级耗时占比（CPU），用于判断量化后哪些算子仍走浮点"""
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(5):
            m(x)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            for _ in range(n_iter):
                m(x)
    rows = []
    for evt in prof.key_averages():
        if evt.self_device_time_total <= 0 and evt.self_cpu_time_total <= 0:
            continue
        rows.append((evt.key, evt.self_cpu_time_total / 1000.0, evt.count))
    rows.sort(key=lambda r: -r[1])
    total_us = sum(r[1] for r in rows)
    print(f"\n[Profile] {tag}  top 算子（累计 {total_us:.1f} ms / {n_iter} 次）")
    for k, ms, c in rows[:12]:
        print(f"   {k:<48}{ms:9.2f} ms  {100 * ms / total_us:5.1f}%  n={c}")
    return [{"op": k, "self_ms": round(ms, 3), "share": round(100 * ms / total_us, 2), "count": c}
            for k, ms, c in rows[:15]]


def main():
    out = {}

    res = load("resnet18", W_RES)
    mv3 = load("mobilenet_v3_small", W_MV3)

    for tag, m, wpath in [("resnet18", res, W_RES), ("mobilenet_v3_small", mv3, W_MV3)]:
        total, detail = count_params(m)
        flops, per_mod = flops_of(m, tag)
        ms = latency(m)
        out[tag] = {
            "params": total,
            "params_M": round(total / 1e6, 4),
            "flops": flops,
            "gflops": round(flops / 1e9, 4),
            "file_MB": round(os.path.getsize(wpath) / 1024 / 1024, 2),
            "latency_ms": round(ms, 2),
            "params_by_module": {k: v for k, v in detail.items()},
            "flops_by_module": {k: int(v) for k, v in sorted(per_mod.items(), key=lambda x: -x[1])},
        }
        print(f"     params={total / 1e6:.2f}M  file={out[tag]['file_MB']}MB  latency={ms:.2f}ms")

    # 量化模型
    int8 = torch.quantization.quantize_dynamic(
        copy.deepcopy(mv3), {nn.Linear, nn.Conv2d}, dtype=torch.qint8
    )
    torch.save(int8.state_dict(), os.path.join(ROOT, "system", "_tmp_int8_recheck.pt"))
    tmp_path = os.path.join(ROOT, "system", "_tmp_int8_recheck.pt")

    fp32_sd = mv3.state_dict()
    int8_sd = int8.state_dict()

    breakdown = quant_byte_breakdown(int8_sd)
    print("\n[量化位宽构成] state_dict 各 dtype 的元素数与体积")
    for d, v in breakdown.items():
        print(f"   {d:<10} {v['numel']:>10,} 个  {v['bytes'] / 1024 / 1024:7.2f} MB  ({v['tensors']} 个张量)")
    fp32_model_bytes = sum(v["bytes"] for v in dtype_breakdown(fp32_sd).values())
    int8_bytes_total = sum(v["bytes"] for v in breakdown.values())
    print(f"   合计 {int8_bytes_total / 1024 / 1024:.2f} MB / 实测文件 "
          f"{os.path.getsize(tmp_path) / 1024 / 1024:.2f} MB")

    print("\n[模块替换情况]")
    kinds_fp32 = module_kinds(mv3)
    kinds_int8 = module_kinds(int8)
    print("   FP32:", kinds_fp32)
    print("   INT8:", kinds_int8)

    ms32 = latency(mv3)
    ms8 = latency(int8)
    print(f"\n[复测耗时] FP32 {ms32:.2f} ms | INT8 {ms8:.2f} ms | 加速 {ms32 / ms8:.2f}x")

    ops_fp32 = profile_ops(mv3, "MobileNetV3-small FP32")
    ops_int8 = profile_ops(int8, "MobileNetV3-small INT8")

    # 统计“量化算子调用次数”占比，用于判断是否真的走了量化路径
    def quant_share(rows):
        q = sum(r["self_ms"] for r in rows if r["op"].startswith(("quantized::", "aten::quantize", "aten::dequantize")))
        tot = sum(r["self_ms"] for r in rows)
        return round(100 * q / tot, 2) if tot else 0.0

    out["mobilenet_v3_small_int8"] = {
        "file_MB": round(os.path.getsize(tmp_path) / 1024 / 1024, 2),
        "latency_ms": round(ms8, 2),
        "fp32_latency_ms": round(ms32, 2),
        "speedup": round(ms32 / ms8, 2),
        "state_dtype_breakdown": breakdown,
        "fp32_state_bytes": fp32_model_bytes,
        "int8_state_bytes": int8_bytes_total,
        "modules_fp32": kinds_fp32,
        "modules_int8": kinds_int8,
        "profile_fp32": ops_fp32,
        "profile_int8": ops_int8,
        "quant_op_share_int8_pct": quant_share(ops_int8),
        "quant_op_share_fp32_pct": quant_share(ops_fp32),
    }

    jp = os.path.join(ROOT, "system", "efficiency_measured.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n已保存", jp)

    try:
        os.remove(tmp_path)
    except OSError:
        pass


if __name__ == "__main__":
    main()