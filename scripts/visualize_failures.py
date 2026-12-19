#!/usr/bin/env python3
"""
Visual Failure-Case Panel Generator (Standalone)
------------------------------------------------
Generates side-by-side comparison panels across any set of models/resolutions
(e.g., GCNet-S vs GCNet-M vs GCNet-L, or GCNet-S vs PIDNet-S) using the
prediction PNGs saved by `eval_benchmark_v2.py --save-preds`.

Every panel prominently displays the exact Cityscapes `image_id` in the title
banner so you can track and compare the exact same frames across S, M, and L
models, highlights completely missed small objects (<32x32 px) in bright yellow
on the error map, and draws red boxes around small GT objects on the RGB image.

Example usage:
  # 1) Auto-select top-6 worst frames for small vulnerable road users (VRU)
  python3 scripts/visualize_failures.py \
      --cityscapes-root ./cityscapes \
      --rank-jsonl ./runs/selected/hpc/gcnet-s_37109_20261202-230132/gcnet-s_512x1024_per_image.jsonl \
      --rank-by small_vru_zero_recall \
      --top-k 6 \
      --pred "GCNet-S (512)=./runs/selected/hpc/gcnet-s_37109_20261202-230132/preds/512x1024" \
      --pred "GCNet-M (512)=./runs/selected/hpc/gcnet-m_37105_20261202-213951/preds/512x1024" \
      --pred "GCNet-L (512)=./runs/selected/hpc/gcnet-l_37106_20261202-214540/preds/512x1024" \
      --out-dir ./runs/failure_panels/gcnet_sml_512

  # 2) Render specific image IDs across models
  python3 scripts/visualize_failures.py \
      --cityscapes-root ./cityscapes \
      --image-ids frankfurt_000001_013016 munster_000042_000019 \
      --pred "GCNet-S (1024)=./runs/selected/hpc/gcnet-s_37109_20261202-230132/preds/1024x2048" \
      --pred "PIDNet-S (1024)=./runs/selected/hpc/pidnet-s_37110_20261202-230142/preds/1024x2048" \
      --out-dir ./runs/failure_panels/selected
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

# Official Cityscapes 19-class color palette (RGB)
CITYSCAPES_PALETTE = np.array([
    [128,  64, 128],  # 0  road
    [244,  35, 232],  # 1  sidewalk
    [ 70,  70,  70],  # 2  building
    [102, 102, 156],  # 3  wall
    [190, 153, 153],  # 4  fence
    [153, 153, 153],  # 5  pole
    [250, 170,  30],  # 6  traffic light
    [220, 220,   0],  # 7  traffic sign
    [107, 142,  35],  # 8  vegetation
    [152, 251, 152],  # 9  terrain
    [ 70, 130, 180],  # 10 sky
    [220,  20,  60],  # 11 person
    [255,   0,   0],  # 12 rider
    [  0,   0, 142],  # 13 car
    [  0,   0,  70],  # 14 truck
    [  0,  60, 100],  # 15 bus
    [  0,  80, 100],  # 16 train
    [  0,   0, 230],  # 17 motorcycle
    [119,  11,  32],  # 18 bicycle
], dtype=np.uint8)

LABEL_ID_TO_TRAIN_ID = np.full(256, 255, dtype=np.uint8)
for _lid, _tid in {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}.items():
    LABEL_ID_TO_TRAIN_ID[_lid] = _tid

SMALL_AREA_MAX = 32 * 32  # 1024 px in native 1024x2048 coordinates


def _resolve_split_dir(root: Path, folder: str, split: str = "val") -> Path:
    for cand in (root / folder / split, root / folder / folder / split):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Could not find {folder}/{split} under {root}")


def index_cityscapes_val(cityscapes_root: str) -> Dict[str, Dict[str, str]]:
    root = Path(cityscapes_root)
    img_root = _resolve_split_dir(root, "leftImg8bit", "val")
    gt_root = _resolve_split_dir(root, "gtFine", "val")

    index: Dict[str, Dict[str, str]] = {}
    for img_p in sorted(glob.glob(str(img_root / "*" / "*_leftImg8bit.png"))):
        p = Path(img_p)
        city = p.parent.name
        stem = p.name.replace("_leftImg8bit.png", "")
        gt_dir = gt_root / city
        tid_p = gt_dir / f"{stem}_gtFine_labelTrainIds.png"
        lid_p = gt_dir / f"{stem}_gtFine_labelIds.png"
        inst_p = gt_dir / f"{stem}_gtFine_instanceIds.png"
        index[stem] = {
            "id": stem,
            "city": city,
            "image": str(p),
            "label": str(tid_p if tid_p.exists() else lid_p),
            "is_train_id": tid_p.exists(),
            "instance": str(inst_p) if inst_p.exists() else "",
        }
    return index


def colorize_train_ids(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask < 19
    rgb[valid] = CITYSCAPES_PALETTE[mask[valid]]
    return rgb


def get_small_instances(inst_map: np.ndarray) -> List[Dict]:
    """Returns list of small (<32^2 px) thing instances with bounding boxes."""
    out = []
    unique_ids, counts = np.unique(inst_map, return_counts=True)
    for iid, area in zip(unique_ids, counts):
        if iid < 1000 or int(area) >= SMALL_AREA_MAX:
            continue
        lid = int(iid // 1000)
        if lid >= 256:
            continue
        tid = int(LABEL_ID_TO_TRAIN_ID[lid])
        if tid == 255:
            continue
        ys, xs = np.where(inst_map == iid)
        out.append({
            "iid": int(iid),
            "train_id": tid,
            "area": int(area),
            "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
        })
    return out


def build_error_overlay(
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    inst_map: np.ndarray | None,
    small_instances: List[Dict],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Creates an error visualization over darkened RGB:
      - Dark gray/RGB: ignored pixels
      - Soft green tint: correct pixels
      - Red: misclassified pixels
      - Bright yellow: completely missed (0% recall) small GT instances
    """
    overlay = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
    valid = gt < 19
    correct = valid & (pred == gt)
    wrong = valid & (pred != gt)

    overlay[correct] = (overlay[correct] * 0.7 + np.array([30, 160, 60]) * 0.3).astype(np.uint8)
    overlay[wrong] = np.array([220, 40, 40], dtype=np.uint8)

    missed_small = 0
    recalls = []
    if inst_map is not None and small_instances:
        for inst in small_instances:
            m = inst_map == inst["iid"]
            c = int(np.sum(pred[m] == inst["train_id"]))
            r = c / float(inst["area"])
            recalls.append(r)
            if c == 0:
                missed_small += 1
                overlay[m] = np.array([255, 230, 0], dtype=np.uint8)

    # Frame mIoU over present classes
    ious = []
    for cls_id in range(19):
        gt_c = gt == cls_id
        pred_c = pred == cls_id
        inter = int(np.sum(gt_c & pred_c))
        union = int(np.sum((gt_c | pred_c) & valid))
        if union > 0:
            ious.append(inter / union)

    stats = {
        "frame_miou_pct": 100.0 * float(np.mean(ious)) if ious else 0.0,
        "small_total": len(small_instances),
        "small_missed": missed_small,
        "small_mean_recall_pct": 100.0 * float(np.mean(recalls)) if recalls else 100.0,
    }
    return overlay, stats


def select_image_ids_from_jsonl(jsonl_path: str, rank_by: str, top_k: int) -> List[str]:
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if rank_by == "lowest_miou":
        rows.sort(key=lambda r: r.get("img_miou_pct", 100.0))
    else:
        rows.sort(key=lambda r: (r.get(rank_by, 0), -r.get("img_miou_pct", 100.0)), reverse=True)
    return [r["id"] for r in rows[:top_k]]


def parse_pred_specs(pred_specs: List[str]) -> List[Tuple[str, Path]]:
    out = []
    for spec in pred_specs:
        if "=" not in spec:
            raise ValueError(f"Expected --pred 'Label=/path/to/preds/dir', got: {spec}")
        label, path_str = spec.split("=", 1)
        p = Path(path_str)
        if not p.is_dir():
            raise FileNotFoundError(f"Prediction directory not found for '{label}': {p}")
        out.append((label.strip(), p))
    return out


def render_panel(
    sample: Dict[str, str],
    pred_runs: List[Tuple[str, Path]],
    out_path: Path,
) -> None:
    rgb = np.asarray(Image.open(sample["image"]).convert("RGB"))
    raw_lbl = np.asarray(Image.open(sample["label"]), dtype=np.uint8)
    gt = raw_lbl if sample["is_train_id"] else LABEL_ID_TO_TRAIN_ID[raw_lbl]
    inst_map = np.asarray(Image.open(sample["instance"]), dtype=np.int32) if sample["instance"] else None
    small_instances = get_small_instances(inst_map) if inst_map is not None else []

    n_rows = 1 + len(pred_runs)
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 4.2 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    # Row 0: RGB (with small-object boxes) + Ground Truth
    ax_rgb, ax_gt = axes[0, 0], axes[0, 1]
    ax_rgb.imshow(rgb)
    for inst in small_instances:
        x0, y0, x1, y1 = inst["bbox"]
        rect = patches.Rectangle(
            (x0 - 2, y0 - 2), (x1 - x0) + 4, (y1 - y0) + 4,
            linewidth=1.2, edgecolor="#ff3333", facecolor="none",
        )
        ax_rgb.add_patch(rect)
    ax_rgb.set_title(
        f"Input RGB  |  Red boxes: {len(small_instances)} small GT instances (<32² px)",
        fontsize=11, fontweight="bold",
    )
    ax_gt.imshow(colorize_train_ids(gt))
    ax_gt.set_title("Ground Truth (19 Cityscapes Classes)", fontsize=11, fontweight="bold")

    # Rows 1..N: Each model's prediction + error map
    for row_idx, (label, pdir) in enumerate(pred_runs, start=1):
        pred_file = pdir / f"{sample['id']}.png"
        if not pred_file.exists():
            raise FileNotFoundError(f"Missing prediction {pred_file} for '{label}'")
        pred = np.asarray(Image.open(pred_file), dtype=np.uint8)
        err_img, stats = build_error_overlay(rgb, gt, pred, inst_map, small_instances)

        ax_p, ax_e = axes[row_idx, 0], axes[row_idx, 1]
        ax_p.imshow(colorize_train_ids(pred))
        ax_p.set_title(
            f"{label}  |  Frame mIoU: {stats['frame_miou_pct']:.1f}%",
            fontsize=11, fontweight="bold",
        )
        ax_e.imshow(err_img)
        ax_e.set_title(
            f"{label} Errors (Red=Wrong, Yellow=Missed Small: "
            f"{stats['small_missed']}/{stats['small_total']}, "
            f"Small Recall: {stats['small_mean_recall_pct']:.1f}%)",
            fontsize=10.5, fontweight="bold",
        )

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Image ID: {sample['id']}   (City: {sample['city']})",
        fontsize=14, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate side-by-side failure-case panels with image IDs")
    parser.add_argument("--cityscapes-root", required=True, help="Cityscapes dataset root")
    parser.add_argument(
        "--pred", action="append", required=True,
        help="Model prediction dir as 'Label=/path/to/preds/<res>' (pass multiple times)",
    )
    parser.add_argument("--image-ids", nargs="*", default=[], help="Explicit Cityscapes image IDs to render")
    parser.add_argument("--rank-jsonl", default="", help="Optional *_per_image.jsonl from eval_benchmark_v2.py")
    parser.add_argument(
        "--rank-by", default="small_vru_zero_recall",
        choices=["small_vru_zero_recall", "small_zero_recall", "lowest_miou"],
        help="Ranking criterion when using --rank-jsonl",
    )
    parser.add_argument("--top-k", type=int, default=6, help="Number of panels to render from --rank-jsonl")
    parser.add_argument("--out-dir", default="./runs/failure_panels", help="Directory to save panel PNGs (default: ./runs/failure_panels)")
    args = parser.parse_args()

    pred_runs = parse_pred_specs(args.pred)
    val_index = index_cityscapes_val(args.cityscapes_root)

    if args.image_ids:
        selected_ids = args.image_ids
    elif args.rank_jsonl:
        selected_ids = select_image_ids_from_jsonl(args.rank_jsonl, args.rank_by, args.top_k)
    else:
        raise ValueError("Provide either --image-ids or --rank-jsonl to choose frames.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Selected image IDs (reuse with --image-ids across S/M/L comparisons):")
    print("  " + " ".join(selected_ids))

    for rank_i, img_id in enumerate(selected_ids, 1):
        if img_id not in val_index:
            raise KeyError(f"Image ID '{img_id}' not found in Cityscapes val split.")
        out_path = out_dir / f"{rank_i:02d}_{img_id}.png"
        render_panel(val_index[img_id], pred_runs, out_path)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
