"""Paired PIDNet-S head fine-tuning at 512x1024 on Cityscapes train."""
import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import eval_benchmark_v2 as bench
from pidnet_inputs import (CHECKPOINT_HASH, PIDNET_REV, SOURCE_HASHES,
                           check_source, check_weights, digest)

HW = (512, 1024)
HELD_OUT_CITY = "bremen"
SEED = 537
WEIGHTS = {"control": 1, "small_vru": 8}
SWEEP = {f"w{w}": w for w in (1, 2, 4, 8, 16, 32)}
MIOU_MARGIN = 0.5


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def training_split(root):
    images = bench._resolve_split_dir(root, "leftImg8bit", "train")
    labels = bench._resolve_split_dir(root, "gtFine", "train")
    train, dev = [], []
    for image in sorted(images.glob("*/*_leftImg8bit.png")):
        city = image.parent.name
        key = image.name.removesuffix("_leftImg8bit.png")
        base = labels / city
        label = base / f"{key}_gtFine_labelIds.png"
        instance = base / f"{key}_gtFine_instanceIds.png"
        if not label.is_file() or not instance.is_file():
            raise FileNotFoundError(f"Missing training annotation for {key}")
        group = dev if city == HELD_OUT_CITY else train
        group.append(dict(id=key, city=city, image=str(image), label=str(label),
                          is_train_id=False, instance=str(instance)))
    if (len(train), len(dev)) != (2659, 316) or len({x["id"] for x in train + dev}) != 2975:
        raise ValueError(f"Expected complete Cityscapes train. Found {len(train)} + {len(dev)}")
    return train, dev


def targets(raw, instances):
    # Areas are measured before subsampling. Group IDs (<1000) are excluded.
    counts = np.bincount(instances.ravel())
    ids = np.arange(len(counts))
    small = (counts < 1024) & np.isin(ids // 1000, [24, 25, 32, 33])
    label = bench.LABEL_ID_TO_TRAIN_ID[raw[1::2, 1::2]]
    focus = small[instances[1::2, 1::2]] & np.isin(label, list(bench.VRU_TRAIN_IDS))
    return label, focus


class TrainImages(Dataset):
    make_targets = staticmethod(targets)

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(row["image"]) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        with Image.open(row["label"]) as im:
            raw = np.array(im, dtype=np.uint8)
        with Image.open(row["instance"]) as im:
            instances = np.array(im, dtype=np.int32)
        if raw.shape != (1024, 2048) or raw.shape != instances.shape or raw.shape != rgb.shape[:2]:
            raise ValueError(f"Unexpected size for {row['id']}")
        return rgb, *self.make_targets(raw, instances)


def load_base(repo, checkpoint, device):
    check_source(repo)
    check_weights(checkpoint)
    sys.path.insert(0, str(repo.resolve()))
    from models.pidnet import get_pred_model

    model = get_pred_model("pidnet-s", 19)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    # Require every inference tensor. Exclude only the training-only extras.
    model.load_state_dict({k: state["model." + k] for k in model.state_dict()}, strict=True)
    model.eval().requires_grad_(False)
    return model.to(device)


def train_models(base, rows, args, output, device, weights):
    models, optimizers = {}, {}
    gcnet = hasattr(base, "decode_head")
    for name in weights:
        model = copy.deepcopy(base.decode_head if gcnet else base)
        # Keep BN statistics fixed and train only fusion and segmentation head.
        if gcnet:
            model.head.requires_grad_(True)
            model.conv_seg.requires_grad_(True)
        else:
            model.dfm.requires_grad_(True)
            model.final_layer.requires_grad_(True)
        models[name] = model
        optimizers[name] = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=0.001,
            momentum=0.9, weight_decay=0.0005)
    loader = DataLoader(TrainImages(rows), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=True,
                        prefetch_factor=1 if args.workers else None)
    mean = torch.tensor(bench.IMAGENET_MEAN, device=device)
    std = torch.tensor(bench.IMAGENET_STD, device=device)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        totals = dict.fromkeys(weights, 0.0)
        seen, focus_pixels = 0, 0
        for step, (rgb, labels, focus) in enumerate(loader, 1):
            x = rgb.to(device).permute(0, 3, 1, 2).float()
            x = F.interpolate(x, HW, mode="bilinear", align_corners=False, antialias=True)
            x.div_(255).sub_(mean).div_(std)
            focus_pixels += int(focus.sum())
            y, focus = labels.to(device).long(), focus.to(device)
            if torch.rand(()).item() < 0.5:
                x, y, focus = x.flip(-1), y.flip(-1), focus.flip(-1)
            seen += len(x)
            if gcnet:
                features = base.extract_feat(x)
            for name, weight in weights.items():
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                logits = F.interpolate(models[name](features if gcnet else x), HW,
                                       mode="bilinear", align_corners=not gcnet)
                ce = F.cross_entropy(logits, y, ignore_index=255, reduction="none")
                pixel_weights = (y != 255).float() * (1 + (weight - 1) * focus.float())
                loss = (pixel_weights * ce).sum() / pixel_weights.sum().clamp_min(1)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {name}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(models[name].parameters(), 5, error_if_nonfinite=True)
                opt.step()
                totals[name] += loss.item()
            if step == 1 or step % 50 == 0 or step == len(loader):
                progress = dict(epoch=epoch, step=step, steps=len(loader), images=seen,
                                focus_pixels=focus_pixels, seconds=round(time.monotonic() - start, 2),
                                mean_batch_loss={k: v / step for k, v in totals.items()},
                                allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20))
                print(json.dumps(progress), flush=True)
                with (output / "train.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(progress) + "\n")
        if not focus_pixels:
            raise ValueError("No small VRU targets were found")
        if args.sweep and epoch not in args.save_epochs:
            continue
        for name, model in models.items():
            before = base.decode_head.conv_seg if gcnet else base.final_layer.conv2
            after = model.conv_seg if gcnet else model.final_layer.conv2
            if torch.equal(after.weight, before.weight):
                raise RuntimeError(f"{name} did not update")
            tmp = output / f"{name}.tmp"
            torch.save(model.state_dict(), tmp)
            tmp.replace(output / f"{name}_epoch{epoch}.pt")
        if args.sweep or epoch == args.epochs:
            yield epoch, models


def select_checkpoint(reports, epochs):
    candidates = []
    for epoch in epochs:
        control = reports[f"dev_w1_epoch{epoch}"]
        for name, weight in SWEEP.items():
            tag = f"dev_{name}_epoch{epoch}"
            row = reports[tag]
            if not row["small_vru"] or row["small_vru"] != control["small_vru"]:
                raise ValueError("Inconsistent small VRU counts")
            if row["mIoU_pct"] >= control["mIoU_pct"] - MIOU_MARGIN:
                candidates.append((row["missed"], -row["mIoU_pct"], weight, epoch, tag))
    _, _, weight, epoch, tag = min(candidates)
    return dict(split="dev", weight=weight, epoch=epoch, treatment=tag,
                checkpoint=f"w{weight}_epoch{epoch}.pt", control=f"w1_epoch{epoch}.pt",
                miou_margin_pp=MIOU_MARGIN)


def evaluate(model, rows, folder, device, provenance):
    folder.mkdir()
    name = provenance["model"]
    wrapper = (bench.GCNetWrapper(model.eval(), name, provenance["deploy_info"])
               if name.startswith("gcnet") else bench.PIDNetWrapper(model.eval(), name))
    result = bench.evaluate_resolution(wrapper, rows, HW, device, folder,
                                       warmup_iters=10, align_corners=provenance["align_corners"])
    records = [json.loads(line) for line in
               (folder / f"{name}_512x1024_per_image.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in records]
    if ids != [r["id"] for r in rows] or len(set(ids)) != len(rows):
        raise ValueError("Evaluation IDs do not match")
    count = sum(r["small_vru_total"] for r in records)
    misses = sum(r["small_vru_zero_recall"] for r in records)
    report = dict(mIoU_pct=result["mIoU_pct"], images=len(rows), missed=misses,
                  small_vru=count, miss_pct=round(100 * misses / count, 4) if count else None)
    save_json(folder / "summary.json", dict(provenance=provenance,
              results={"512x1024": result}, small_vru=report))
    print(folder.name, report, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cityscapes-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pidnet-repo", type=Path, default=Path("PIDNet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Four train frames and two dev frames only")
    parser.add_argument("--sweep", action="store_true", help="Six loss weights, Bremen evaluation only")
    args = parser.parse_args()
    args.epochs = 1 if args.smoke else (10 if args.sweep else 2)
    args.save_epochs = [1] if args.smoke else ([2, 5, 10] if args.sweep else [1, 2])
    weights = SWEEP if args.sweep else WEIGHTS
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid loader settings")
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    rows, dev = training_split(args.cityscapes_root)
    if args.smoke:
        rows, dev = rows[:4], dev[:2]
    use_val = not (args.smoke or args.sweep)
    val = bench.discover_cityscapes_val(str(args.cityscapes_root)) if use_val else []
    if use_val and (len(val) != 500 or len({r["id"] for r in val}) != 500
                           or any(not r["instance"] for r in val)):
        raise ValueError("Expected 500 unique validation frames with instance masks")
    if {r["id"] for r in rows + dev} & {r["id"] for r in val}:
        raise ValueError("Train and validation IDs overlap")
    base = load_base(args.pidnet_repo, args.checkpoint, device)
    revision = os.environ.get("SEG_COMMIT")
    if not revision:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    meta = dict(run=output.name, time_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                smoke=args.smoke, git_revision=revision, pidnet_revision=PIDNET_REV,
                source_hashes=SOURCE_HASHES, input_sha256=CHECKPOINT_HASH,
                script_sha256=digest(Path(__file__)), evaluator_sha256=digest(Path(bench.__file__)),
                python=platform.python_version(), torch=torch.__version__, cuda_runtime=torch.version.cuda,
                gpu_name=torch.cuda.get_device_name(device), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                image=os.environ.get("SEG_IMAGE"), seed=SEED, model="pidnet-s",
                align_corners=True, precision="FP32 (TF32 disabled)", preproc_device="gpu",
                train_batch_size=args.batch_size, epochs=args.epochs, loss_multipliers=weights,
                save_epochs=args.save_epochs, sweep=args.sweep, workers=args.workers,
                train_images=len(rows), dev_images=len(dev), held_out_city=HELD_OUT_CITY,
                trainable_modules=["dfm", "final_layer"], lr=0.001, momentum=0.9, weight_decay=0.0005)
    save_json(output / "config.json", meta)
    print(json.dumps(meta), flush=True)
    reports = {}
    for epoch, models in train_models(base, rows, args, output, device, weights):
        for split, samples in [("dev", dev), ("val", val)]:
            if not samples:
                continue
            for name in ["pretrained", *models]:
                original = name == "pretrained"
                if original and f"{split}_pretrained" in reports:
                    continue
                path = args.checkpoint if original else output / f"{name}_epoch{epoch}.pt"
                model = base if original else models[name]
                if not original:
                    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
                tag = f"{split}_{name}"
                if args.sweep and not original:
                    tag += f"_epoch{epoch}"
                info = dict(meta, split=split, treatment=name, checkpoint=str(path),
                            epoch=0 if original else epoch, checkpoint_sha256=digest(path),
                            batch_size=1, warmup=10, save_preds=False)
                reports[tag] = evaluate(model, samples, output / tag, device, info)
                save_json(output / "comparison.json", reports)
    if args.sweep and not args.smoke:
        selection = select_checkpoint(reports, args.save_epochs)
        save_json(output / "selection.json", selection)
        print("Bremen selection", selection, flush=True)
    save_json(output / "complete.json", {"completed_utc": datetime.now(timezone.utc).isoformat()})
    print("Complete", output, flush=True)


if __name__ == "__main__":
    main()
