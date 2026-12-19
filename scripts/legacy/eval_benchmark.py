#!/usr/bin/env python3
"""
Unified Cityscapes Validation Benchmark: GCNet-S vs. PIDNet-S
-------------------------------------------------------------
Evaluates pretrained road-scene semantic segmentation models under identical
preprocessing, resizing, timing, memory tracking, per-class mIoU, and
instance-area small-object pixel recall on either a local GPU (e.g. GTX 1060)
or an HPC GPU (e.g. NVIDIA A40).

Example usage:
  # 5-image smoke test (GCNet-S)
  python3 scripts/legacy/eval_benchmark.py \
      --model gcnet-s \
      --gcnet-repo ./GCNet \
      --gcnet-config ./GCNet/gcnet-s_4xb3-120k_cityscapes-1024x1024.py \
      --checkpoint ./checkpoints/gcnet-s_cityscapes.pth \
      --cityscapes-root ./cityscapes \
      --resolutions 512x1024 768x1536 1024x2048 \
      --limit 5

  # Full 500-image val sweep (PIDNet-S)
  python3 scripts/legacy/eval_benchmark.py \
      --model pidnet-s \
      --pidnet-repo ./PIDNet \
      --checkpoint ./checkpoints/PIDNet_S_Cityscapes_val.pt \
      --cityscapes-root ./cityscapes \
      --resolutions 512x1024 768x1536 1024x2048
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Cityscapes 19-class definitions & official labelId -> trainId mapping
# ---------------------------------------------------------------------------
CITYSCAPES_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence",
    "pole", "traffic light", "traffic sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

# Official Cityscapes labelId -> trainId (0..18), 255 = ignore
LABEL_ID_TO_TRAIN_ID = np.full(256, 255, dtype=np.uint8)
_RAW_ID_MAP = {
    7: 0,   # road
    8: 1,   # sidewalk
    11: 2,  # building
    12: 3,  # wall
    13: 4,  # fence
    17: 5,  # pole
    19: 6,  # traffic light
    20: 7,  # traffic sign
    21: 8,  # vegetation
    22: 9,  # terrain
    23: 10, # sky
    24: 11, # person (thing)
    25: 12, # rider (thing)
    26: 13, # car (thing)
    27: 14, # truck (thing)
    28: 15, # bus (thing)
    31: 16, # train (thing)
    32: 17, # motorcycle (thing)
    33: 18, # bicycle (thing)
}
for _lid, _tid in _RAW_ID_MAP.items():
    LABEL_ID_TO_TRAIN_ID[_lid] = _tid

# ImageNet RGB mean/std (matches both GCNet config and PIDNet)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Default instance-area buckets in native 1024x2048 ground-truth pixels
# (COCO-style thresholds: <32^2, 32^2..96^2, >=96^2)
DEFAULT_AREA_BUCKETS = [
    ("small", 0, 32 * 32),
    ("medium", 32 * 32, 96 * 96),
    ("large", 96 * 96, 10**9),
]


# ---------------------------------------------------------------------------
# Unified Model Wrappers
# ---------------------------------------------------------------------------
class SegModelWrapper:
    """Thin common interface so GCNet-S and PIDNet-S share identical eval/timing."""

    def __init__(self, model: nn.Module, name: str, deploy_info: Dict):
        self.model = model
        self.name = name
        self.deploy_info = deploy_info

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Takes normalized FP32 RGB tensor [1, 3, H, W] on GPU, returns logits [1, 19, h, w]."""
        raise NotImplementedError


class GCNetWrapper(SegModelWrapper):
    def __init__(self, model: nn.Module, deploy_info: Dict):
        super().__init__(model, "gcnet-s", deploy_info)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        # Directly call backbone + decode_head for pure model-forward timing
        # (avoids mmseg DataSample/list packaging overhead in the timed loop).
        feats = self.model.extract_feat(x)
        logits = self.model.decode_head(feats)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        return logits


class PIDNetWrapper(SegModelWrapper):
    def __init__(self, model: nn.Module):
        super().__init__(model, "pidnet-s", {"reparameterized": False, "note": "not applicable"})

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        # In augment=False mode PIDNet returns a single tensor [1, 19, H/8, W/8];
        # in augment=True mode it returns [x_extra_p, x_out, x_extra_d].
        if isinstance(out, (list, tuple)):
            return out[1]
        return out


def _try_convert_gcnet_to_deploy(model: nn.Module, device: torch.device, skip_deploy: bool) -> Dict:
    """
    Converts GCNet multi-branch training blocks into single-path inference blocks
    and verifies numerical equivalence before vs. after fusion.
    """
    info: Dict = {"reparameterized": False, "method": None, "max_abs_diff": None}
    if skip_deploy:
        info["note"] = "skipped via --no-deploy"
        return info

    backbone = getattr(model, "backbone", model)
    candidate_methods = ["switch_to_deploy", "reparameterize", "convert_to_deploy", "fuse"]
    fn_name = next((m for m in candidate_methods if callable(getattr(backbone, m, None))), None)

    if fn_name is None:
        # Also check sub-modules (some implementations expose switch_to_deploy per block)
        block_fns = [m for m in backbone.modules() if callable(getattr(m, "switch_to_deploy", None))]
        if not block_fns:
            info["warning"] = (
                "No deploy/reparameterization method found on GCNet backbone. "
                "Check GCNet's torch_speed.py and update _try_convert_gcnet_to_deploy()."
            )
            return info
        fn_name = "module.switch_to_deploy"

    # Measure pre-fusion output on a deterministic dummy tensor
    torch.manual_seed(0)
    dummy = torch.randn(1, 3, 256, 512, device=device, dtype=torch.float32)
    with torch.inference_mode():
        pre_out = model.decode_head(model.extract_feat(dummy))
        if isinstance(pre_out, (list, tuple)):
            pre_out = pre_out[0]

    # Run conversion in-place
    if fn_name == "module.switch_to_deploy":
        for m in backbone.modules():
            if callable(getattr(m, "switch_to_deploy", None)):
                m.switch_to_deploy()
    else:
        getattr(backbone, fn_name)()

    model.to(device).eval()

    # Verify numerical equivalence
    with torch.inference_mode():
        post_out = model.decode_head(model.extract_feat(dummy))
        if isinstance(post_out, (list, tuple)):
            post_out = post_out[0]

    max_diff = float((pre_out - post_out).abs().max().item())
    info.update({
        "reparameterized": True,
        "method": fn_name,
        "max_abs_diff": max_diff,
    })
    return info


def load_gcnet(
    gcnet_repo: str,
    config_path: str,
    checkpoint_path: str,
    device: torch.device,
    skip_deploy: bool = False,
) -> GCNetWrapper:
    repo_mmseg = os.path.join(os.path.abspath(gcnet_repo), "mmsegmentation")
    if os.path.isdir(repo_mmseg) and repo_mmseg not in sys.path:
        sys.path.insert(0, repo_mmseg)

    from mmseg.apis import init_model  # noqa: E402

    model = init_model(config_path, checkpoint_path, device=str(device))
    model.eval()
    deploy_info = _try_convert_gcnet_to_deploy(model, device, skip_deploy=skip_deploy)
    return GCNetWrapper(model, deploy_info)


def load_pidnet(
    pidnet_repo: str,
    checkpoint_path: str,
    device: torch.device,
) -> PIDNetWrapper:
    repo_abs = os.path.abspath(pidnet_repo)
    if repo_abs not in sys.path:
        sys.path.insert(0, repo_abs)

    from models import pidnet as pidnet_mod  # noqa: E402

    model = pidnet_mod.get_pred_model("pidnet-s", 19)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    model_dict = model.state_dict()
    cleaned = {}
    for k, v in ckpt.items():
        # Strip common DistributedDataParallel / wrapper prefixes
        for prefix in ("model.", "module."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        if k in model_dict and model_dict[k].shape == v.shape:
            cleaned[k] = v

    missing = set(model_dict.keys()) - set(cleaned.keys())
    if missing:
        print(f"[WARN] PIDNet missing {len(missing)} keys (first 5): {sorted(missing)[:5]}")
    model_dict.update(cleaned)
    model.load_state_dict(model_dict)
    model.to(device).eval()
    return PIDNetWrapper(model)


# ---------------------------------------------------------------------------
# Dataset Discovery & Preprocessing
# ---------------------------------------------------------------------------
def discover_cityscapes_val(cityscapes_root: str) -> List[Dict[str, str]]:
    img_root = Path(cityscapes_root) / "leftImg8bit" / "leftImg8bit" / "val"
    gt_root = Path(cityscapes_root) / "gtFine" / "gtFine" / "val"

    img_paths = sorted(glob.glob(str(img_root / "*" / "*_leftImg8bit.png")))
    if not img_paths:
        raise FileNotFoundError(
            f"No validation images found under {img_root}. "
            "Expected leftImg8bit/val/<city>/*_leftImg8bit.png"
        )

    samples = []
    for img_p in img_paths:
        p = Path(img_p)
        city = p.parent.name
        stem = p.name.replace("_leftImg8bit.png", "")
        gt_dir = gt_root / city

        train_id_path = gt_dir / f"{stem}_gtFine_labelTrainIds.png"
        label_id_path = gt_dir / f"{stem}_gtFine_labelIds.png"
        inst_id_path = gt_dir / f"{stem}_gtFine_instanceIds.png"

        if train_id_path.exists():
            label_path = str(train_id_path)
            is_train_id = True
        elif label_id_path.exists():
            label_path = str(label_id_path)
            is_train_id = False
        else:
            raise FileNotFoundError(f"Missing label file for {stem} in {gt_dir}")

        samples.append({
            "id": stem,
            "city": city,
            "image": str(p),
            "label": label_path,
            "is_train_id": is_train_id,
            "instance": str(inst_id_path) if inst_id_path.exists() else "",
        })
    return samples


def preprocess_image(img_pil: Image.Image, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Resizes RGB PIL image to (H, W) with bilinear interpolation and applies ImageNet norm."""
    h, w = target_hw
    if img_pil.size != (w, h):
        img_resized = img_pil.resize((w, h), Image.BILINEAR)
    else:
        img_resized = img_pil
    arr = np.asarray(img_resized, dtype=np.float32) / 255.0  # (H, W, 3) RGB
    arr = arr.transpose(2, 0, 1)  # (3, H, W)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)  # (1, 3, H, W)


def load_gt_train_ids(label_path: str, is_train_id: bool) -> np.ndarray:
    arr = np.asarray(Image.open(label_path), dtype=np.uint8)
    if is_train_id:
        return arr
    return LABEL_ID_TO_TRAIN_ID[arr]


# ---------------------------------------------------------------------------
# Metrics: Confusion Matrix mIoU & Instance-Area Small-Object Pixel Recall
# ---------------------------------------------------------------------------
def update_confusion_matrix(
    cm: np.ndarray, pred: np.ndarray, gt: np.ndarray, num_classes: int = 19, ignore_index: int = 255
) -> None:
    mask = (gt != ignore_index) & (gt < num_classes)
    if not np.any(mask):
        return
    idx = gt[mask].astype(np.int64) * num_classes + pred[mask].astype(np.int64)
    cm += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def compute_miou(cm: np.ndarray) -> Tuple[float, Dict[str, float]]:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1.0), np.nan)
    per_class = {
        cls_name: (round(float(v) * 100.0, 4) if not np.isnan(v) else None)
        for cls_name, v in zip(CITYSCAPES_CLASSES, iou)
    }
    miou = float(np.nanmean(iou) * 100.0)
    return miou, per_class


def update_instance_recall(
    inst_stats: Dict,
    pred: np.ndarray,
    inst_map: np.ndarray,
    area_buckets: List[Tuple[str, int, int]] = DEFAULT_AREA_BUCKETS,
    miss_thresh: float = 0.05,
) -> None:
    """
    Computes per-instance pixel recall in native 1024x2048 ground-truth coordinates.
    Cityscapes instanceIds >= 1000 encode: labelId = iid // 1000.
    """
    unique_ids, counts = np.unique(inst_map, return_counts=True)
    for iid, area in zip(unique_ids, counts):
        if iid < 1000:
            continue  # stuff / crowd / ignore
        label_id = int(iid // 1000)
        if label_id >= 256:
            continue
        train_id = int(LABEL_ID_TO_TRAIN_ID[label_id])
        if train_id == 255:
            continue

        area_int = int(area)
        bucket = next(name for name, lo, hi in area_buckets if lo <= area_int < hi)
        mask = inst_map == iid
        correct_px = int(np.sum(pred[mask] == train_id))
        recall = correct_px / float(area_int)

        cls_name = CITYSCAPES_CLASSES[train_id]
        for key in (bucket, f"{cls_name}:{bucket}"):
            s = inst_stats[key]
            s["count"] += 1
            s["sum_recall"] += recall
            s["sum_correct_px"] += correct_px
            s["sum_total_px"] += area_int
            if recall == 0.0:
                s["zero_recall"] += 1
            if recall < miss_thresh:
                s["missed_lt_thresh"] += 1


def summarize_instance_stats(inst_stats: Dict) -> Dict:
    out = {}
    for key, s in sorted(inst_stats.items()):
        n = s["count"]
        if n == 0:
            continue
        out[key] = {
            "instances": n,
            "mean_instance_pixel_recall_pct": round(100.0 * s["sum_recall"] / n, 3),
            "pixel_weighted_recall_pct": round(100.0 * s["sum_correct_px"] / max(1, s["sum_total_px"]), 3),
            "zero_recall_rate_pct": round(100.0 * s["zero_recall"] / n, 3),
            "missed_lt_5pct_rate_pct": round(100.0 * s["missed_lt_thresh"] / n, 3),
        }
    return out


# ---------------------------------------------------------------------------
# Resolution Evaluation Loop
# ---------------------------------------------------------------------------
def parse_resolutions(res_list: List[str]) -> List[Tuple[int, int]]:
    out = []
    for item in res_list:
        h_s, w_s = item.lower().split("x")
        out.append((int(h_s), int(w_s)))
    return out


def evaluate_resolution(
    wrapper: SegModelWrapper,
    samples: List[Dict[str, str]],
    target_hw: Tuple[int, int],
    device: torch.device,
    out_dir: Path,
    warmup_iters: int = 10,
    align_corners: bool = False,
) -> Dict:
    res_tag = f"{target_hw[0]}x{target_hw[1]}"
    jsonl_path = out_dir / f"{wrapper.name}_{res_tag}_per_image.jsonl"

    # Warm-up GPU kernels at this exact input resolution
    dummy = torch.randn(1, 3, target_hw[0], target_hw[1], device=device, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(warmup_iters):
            _ = wrapper.forward_logits(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    cm = np.zeros((19, 19), dtype=np.int64)
    inst_stats = defaultdict(lambda: {
        "count": 0, "sum_recall": 0.0, "sum_correct_px": 0,
        "sum_total_px": 0, "zero_recall": 0, "missed_lt_thresh": 0,
    })

    fwd_times_ms: List[float] = []
    e2e_times_ms: List[float] = []

    use_cuda = device.type == "cuda"
    start_ev = torch.cuda.Event(enable_timing=True) if use_cuda else None
    end_ev = torch.cuda.Event(enable_timing=True) if use_cuda else None

    with open(jsonl_path, "w", encoding="utf-8") as jf, torch.inference_mode():
        for idx, sample in enumerate(samples, 1):
            img_pil = Image.open(sample["image"]).convert("RGB")
            gt = load_gt_train_ids(sample["label"], sample["is_train_id"])
            gt_h, gt_w = gt.shape

            # --- End-to-end start (after disk read): resize + norm + H2D + forward + upsample + argmax + D2H
            if use_cuda:
                torch.cuda.synchronize(device)
            t_e2e_0 = time.perf_counter()

            x_cpu = preprocess_image(img_pil, target_hw)
            x = x_cpu.to(device, non_blocking=False)

            # --- Pure model-forward timing (CUDA events)
            if use_cuda:
                start_ev.record()
                logits = wrapper.forward_logits(x)
                end_ev.record()
                torch.cuda.synchronize(device)
                fwd_ms = float(start_ev.elapsed_time(end_ev))
            else:
                t_f0 = time.perf_counter()
                logits = wrapper.forward_logits(x)
                fwd_ms = (time.perf_counter() - t_f0) * 1000.0

            # Upsample logits to native ground-truth resolution before argmax
            if logits.shape[-2:] != (gt_h, gt_w):
                logits_up = F.interpolate(
                    logits, size=(gt_h, gt_w), mode="bilinear", align_corners=align_corners
                )
            else:
                logits_up = logits
            pred = logits_up.argmax(dim=1).squeeze(0).to("cpu", dtype=torch.uint8).numpy()

            if use_cuda:
                torch.cuda.synchronize(device)
            e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0

            fwd_times_ms.append(fwd_ms)
            e2e_times_ms.append(e2e_ms)

            # Update confusion matrix
            update_confusion_matrix(cm, pred, gt)

            # Update instance-area pixel recall (if instanceIds.png exists)
            if sample["instance"]:
                inst_map = np.asarray(Image.open(sample["instance"]), dtype=np.int32)
                update_instance_recall(inst_stats, pred, inst_map)

            # Incremental per-image log (crash/preemption safe on HPC)
            jf.write(json.dumps({
                "id": sample["id"],
                "city": sample["city"],
                "fwd_ms": round(fwd_ms, 4),
                "e2e_ms": round(e2e_ms, 4),
            }) + "\n")
            if idx % 25 == 0 or idx == len(samples):
                jf.flush()
                print(
                    f"[{wrapper.name} | {res_tag}] {idx}/{len(samples)} "
                    f"med_fwd={np.median(fwd_times_ms):.2f} ms | med_e2e={np.median(e2e_times_ms):.2f} ms",
                    flush=True,
                )

    miou, per_class_iou = compute_miou(cm)
    peak_alloc_mib = (torch.cuda.max_memory_allocated(device) / (1024**2)) if use_cuda else 0.0
    peak_res_mib = (torch.cuda.max_memory_reserved(device) / (1024**2)) if use_cuda else 0.0

    fwd_arr = np.asarray(fwd_times_ms, dtype=np.float64)
    e2e_arr = np.asarray(e2e_times_ms, dtype=np.float64)

    return {
        "resolution_hw": list(target_hw),
        "num_images": len(samples),
        "mIoU_pct": round(miou, 4),
        "per_class_IoU_pct": per_class_iou,
        "latency_forward_ms": {
            "median": round(float(np.median(fwd_arr)), 4),
            "p95": round(float(np.percentile(fwd_arr, 95)), 4),
            "mean": round(float(np.mean(fwd_arr)), 4),
            "fps_from_median": round(1000.0 / float(np.median(fwd_arr)), 2),
        },
        "latency_e2e_ms": {
            "median": round(float(np.median(e2e_arr)), 4),
            "p95": round(float(np.percentile(e2e_arr, 95)), 4),
            "mean": round(float(np.mean(e2e_arr)), 4),
            "fps_from_median": round(1000.0 / float(np.median(e2e_arr)), 2),
        },
        "peak_gpu_memory_mib": {
            "allocated": round(peak_alloc_mib, 2),
            "reserved": round(peak_res_mib, 2),
        },
        "instance_area_recall": summarize_instance_stats(inst_stats),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Cityscapes val benchmark for GCNet-S and PIDNet-S")
    parser.add_argument("--model", required=True, choices=["gcnet-s", "pidnet-s"])
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pth or .pt)")
    parser.add_argument("--cityscapes-root", required=True, help="Root containing leftImg8bit/ and gtFine/")
    parser.add_argument("--gcnet-repo", default="./GCNet", help="Path to cloned gyyang23/GCNet repo")
    parser.add_argument("--gcnet-config", default="", help="Path to GCNet mmseg config .py")
    parser.add_argument("--pidnet-repo", default="./PIDNet", help="Path to cloned XuJiacong/PIDNet repo")
    parser.add_argument(
        "--resolutions", nargs="+", default=["512x1024", "768x1536", "1024x2048"],
        help="Input resolutions as HxW (default: 512x1024 768x1536 1024x2048)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N images (0 = all 500)")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up iterations per resolution")
    parser.add_argument("--align-corners", action="store_true", help="Use align_corners=True for logit upsampling")
    parser.add_argument("--no-deploy", action="store_true", help="Skip GCNet deploy reparameterization (debug only)")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default="./runs/local", help="Base output directory (default: ./runs/local)")
    args = parser.parse_args()

    device = torch.device(args.device)
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir) / f"{args.model}_{job_id}_{run_stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    samples = discover_cityscapes_val(args.cityscapes_root)
    if args.limit > 0:
        samples = samples[:args.limit]
    print(f"Loaded {len(samples)} Cityscapes val pairs. Output dir: {out_dir}", flush=True)

    if args.model == "gcnet-s":
        if not args.gcnet_config:
            raise ValueError("--gcnet-config is required when --model gcnet-s")
        wrapper = load_gcnet(
            args.gcnet_repo, args.gcnet_config, args.checkpoint, device, skip_deploy=args.no_deploy
        )
    else:
        wrapper = load_pidnet(args.pidnet_repo, args.checkpoint, device)

    num_params = sum(p.numel() for p in wrapper.model.parameters())
    print(
        f"Model={wrapper.name} | Params={num_params / 1e6:.2f}M | Deploy={wrapper.deploy_info}",
        flush=True,
    )

    resolutions = parse_resolutions(args.resolutions)
    results_by_res = {}
    for hw in resolutions:
        res_key = f"{hw[0]}x{hw[1]}"
        results_by_res[res_key] = evaluate_resolution(
            wrapper=wrapper,
            samples=samples,
            target_hw=hw,
            device=device,
            out_dir=out_dir,
            warmup_iters=args.warmup,
            align_corners=args.align_corners,
        )

    summary = {
        "provenance": {
            "timestamp": run_stamp,
            "slurm_job_id": job_id,
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "model": wrapper.name,
            "checkpoint": os.path.abspath(args.checkpoint),
            "num_params": num_params,
            "deploy_info": wrapper.deploy_info,
            "precision": "FP32",
            "batch_size": 1,
            "align_corners": args.align_corners,
        },
        "results": results_by_res,
    }

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved summary to {summary_path}")
    for rk, rv in results_by_res.items():
        print(
            f"  {rk:10s} | mIoU={rv['mIoU_pct']:6.2f}% | "
            f"fwd={rv['latency_forward_ms']['median']:6.2f} ms (P95 {rv['latency_forward_ms']['p95']:6.2f}) | "
            f"e2e={rv['latency_e2e_ms']['median']:6.2f} ms | "
            f"VRAM={rv['peak_gpu_memory_mib']['allocated']:6.1f} MiB"
        )


if __name__ == "__main__":
    main()
