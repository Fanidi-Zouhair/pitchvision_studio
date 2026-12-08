r"""
Convert trained PVDet-A (.pth) checkpoints (A1, A2, A3) to static OpenVINO FP16
for PitchVision Studio (`backend/models/pvdet_A1_fp16.xml`, etc.).

Usage:
  C:\Users\hp\Documents\model_ai\venv\Scripts\python.exe scripts\convert_pvdet_to_openvino.py
"""
import os
import sys
import glob
import time
import argparse
import numpy as np
import torch
import openvino as ov

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "training"))
from train_pvdet_a import PVDetNet, DET_IMG_W, DET_IMG_H, REG_MAX  # noqa: E402

MODELS_DIR = os.path.join(PROJECT_ROOT, "backend", "models")
DOWNLOADS_DIR = os.path.join(os.path.expanduser("~"), "Downloads")
SEARCH_DIRS = [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "checkpoints"), DOWNLOADS_DIR]

TARGETS = [
    ("pvdet_A1", "best_pvdet_A1*.pth"),
    ("pvdet_A2", "best_pvdet_A2*.pth"),
    ("pvdet_A3", "best_pvdet_A3*.pth"),
]


def find_latest(pattern: str):
    hits = []
    for d in SEARCH_DIRS:
        if os.path.isdir(d):
            hits.extend(glob.glob(os.path.join(d, pattern)))
    if not hits:
        return None
    hits.sort(key=os.path.getmtime, reverse=True)
    return hits[0]


def convert_pvdet_checkpoint(pth_path: str, out_xml: str):
    print(f"\n[CONVERT] Loading {pth_path}")
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", "?")
    metrics = ckpt.get("metrics", {})
    backbone = ckpt.get("backbone", "repvit_m0_9.dist_450e_in1k")
    fallback = ckpt.get("fallback_backbone", "repvit_m0_9")
    fpn_ch = int(ckpt.get("fpn_ch", 128))
    head_ch = int(ckpt.get("head_ch", 96))
    img_w = int(ckpt.get("img_w", DET_IMG_W))
    img_h = int(ckpt.get("img_h", DET_IMG_H))
    reg_max = int(ckpt.get("reg_max", REG_MAX))

    print(
        f"  Family={ckpt.get('family', '?')} | Epoch={epoch} | Backbone={backbone} | "
        f"mAP50={metrics.get('mAP50', 0)*100:.2f}% | mAP50:95={metrics.get('mAP50_95', 0)*100:.2f}%"
    )

    net = PVDetNet(
        backbone_name=backbone,
        fallback_backbone=fallback,
        fpn_ch=fpn_ch,
        head_ch=head_ch,
        img_w=img_w,
        img_h=img_h,
        reg_max=reg_max,
        pretrained=False,
    ).eval()
    net.load_state_dict(ckpt["model_state"])
    try:
        from timm.utils import reparameterize_model
        net = reparameterize_model(net).eval()
        print("  [FUSE] Applied structural re-parameterization (RepViT multi-branch -> single conv)")
    except Exception as e:
        print(f"  [WARN] RepViT fusion skipped: {e}")

    dummy = torch.rand(1, 3, img_h, img_w)
    with torch.no_grad():
        pt_boxes, pt_logits = net(dummy, return_dist=False)

    os.makedirs(os.path.dirname(out_xml), exist_ok=True)
    ov_model = ov.convert_model(net, example_input=dummy, input=([1, 3, img_h, img_w],))
    ov.save_model(ov_model, out_xml, compress_to_fp16=True)

    bin_path = out_xml.replace(".xml", ".bin")
    size_mb = (os.path.getsize(out_xml) + os.path.getsize(bin_path)) / (1024 * 1024)
    print(f"  [OK] Saved OpenVINO FP16 -> {out_xml} ({size_mb:.2f} MB)")

    # Parity + speed check
    core = ov.Core()
    dev = "GPU" if "GPU" in core.available_devices else "CPU"
    compiled = core.compile_model(out_xml, dev)
    res = compiled([dummy.numpy()])
    ov_boxes = res[compiled.outputs[0]]
    ov_logits = res[compiled.outputs[1]]

    max_db = float(np.max(np.abs(pt_boxes.numpy() - ov_boxes)))
    max_dl = float(np.max(np.abs(pt_logits.numpy() - ov_logits)))

    # Quick warmup + latency benchmark
    for _ in range(3):
        compiled([dummy.numpy()])
    t0 = time.time()
    n_runs = 15
    for _ in range(n_runs):
        compiled([dummy.numpy()])
    dt_ms = (time.time() - t0) * 1000.0 / n_runs
    print(f"  [PARITY on {dev}] max_diff_boxes={max_db:.4f}px | max_diff_logits={max_dl:.4f} | sync={dt_ms:.1f}ms ({1000.0/dt_ms:.1f} FPS)")


def main():
    parser = argparse.ArgumentParser(description="Convert PVDet-A .pth checkpoints to OpenVINO FP16")
    parser.add_argument("--pth", type=str, default="", help="Optional explicit .pth path")
    parser.add_argument("--out", type=str, default="", help="Optional explicit output .xml path")
    args = parser.parse_args()

    if args.pth:
        out_xml = args.out or os.path.join(MODELS_DIR, "pvdet_custom_fp16.xml")
        convert_pvdet_checkpoint(args.pth, out_xml)
        return

    converted = 0
    for mid, pat in TARGETS:
        pth = find_latest(pat)
        if not pth:
            print(f"[{mid}] Not found (skipped).")
            continue
        out_xml = os.path.join(MODELS_DIR, f"{mid}_fp16.xml")
        convert_pvdet_checkpoint(pth, out_xml)
        converted += 1

    print(f"\n[DONE] Converted {converted} PVDet-A model(s) into {MODELS_DIR}")


if __name__ == "__main__":
    main()
