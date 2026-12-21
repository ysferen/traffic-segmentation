"""PIDNet-S follow-up experiments. Score only the Bremen development split."""
import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import finetune_pidnet as ft
from pidnet_inputs import CHECKPOINT_HASH, PIDNET_REV, SOURCE_HASHES, digest

HEAD = ("dfm", "final_layer")
LATE = HEAD + ("layer5", "layer5_", "layer5_d", "spp")
COMBINED = {f"full_w{w}_ring{r}": (w, r)
            for w, r in [(4, 1), (8, 1), (8, 2), (8, 4), (8, 8), (4, 2)]}
PLANS = {
    "combined": dict.fromkeys(COMBINED, 10),
    "boundary": {"ring2": 5, "ring4": 5, "ring8": 5, "continuous": 5},
    "depth": {"head_decay": 20, "partial": 10, "full": 10},
}


class AreaImages(ft.TrainImages):
    @staticmethod
    def make_targets(raw, instances):
        counts = np.bincount(instances.ravel())
        ids = instances[1::2, 1::2]
        labels = ft.bench.LABEL_ID_TO_TRAIN_ID[raw[1::2, 1::2]]
        valid = np.isin(ids // 1000, [24, 25, 32, 33]) & np.isin(labels, [11, 12, 17, 18])
        return labels, np.where(valid, counts[ids], 0).astype(np.int32)


def maps(y, area, group):
    valid = (y != 255).float()
    if group == "depth":
        return dict.fromkeys(PLANS[group], valid)
    focus = (area > 0) & (area < 1024)
    near = F.max_pool2d(focus.float().unsqueeze(1), 5, stride=1, padding=2).squeeze(1) > 0
    # Never treat another road user, including crowds, as surrounding background.
    ring = near & (y != 11) & (y != 12) & (y != 17) & (y != 18)
    if group == "combined":
        return {name: valid * (1 + (w - 1) * focus.float() + (r - 1) * ring.float())
                for name, (w, r) in COMBINED.items()}
    result = {f"ring{k}": valid * (1 + 7 * focus.float() + (k - 1) * ring.float())
              for k in (2, 4, 8)}
    result["continuous"] = valid * (1 + 7 * (area > 0).float() / (1 + (area.float() / 1024)**2))
    return result


def setup(base, arm, epochs):
    model = copy.deepcopy(base)
    # eval() fixes BN running statistics. Gradients still update unfrozen parameters.
    modules = LATE if arm == "partial" else HEAD
    if arm == "full" or arm in COMBINED:
        model.requires_grad_(True)
    else:
        for name in modules:
            getattr(model, name).requires_grad_(True)
    head, body = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (head if name.split(".")[0] in HEAD else body).append(param)
    groups = [dict(params=head, lr=0.001)]
    if body:
        groups.append(dict(params=body, lr=0.0001))
    opt = torch.optim.SGD(groups, lr=0.001, momentum=0.9, weight_decay=0.0005)
    scheduler = None
    if arm in PLANS["depth"] or arm in COMBINED:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    return model, opt, scheduler


def score(model, dev, out, tag, device, info, results):
    report = ft.evaluate(model, dev, out / tag, device, info)
    data = json.loads((out / tag / "summary.json").read_text())["results"]["512x1024"]
    person = data["per_class_pixels"]["person"]
    report.update(person_precision=person["precision_pct"], person_recall=person["recall_pct"],
                  person_fp=person["false_positive"], person_iou=data["per_class_IoU_pct"]["person"],
                  small_person_recall=data["instance_area_recall"].get("person:small", {}).get(
                      "mean_instance_pixel_recall_pct"))
    results[tag] = report
    ft.save_json(out / "comparison.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=PLANS)
    parser.add_argument("--cityscapes-root", type=Path, required=True)
    parser.add_argument("--pidnet-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(ft.SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    base = ft.load_base(args.pidnet_repo, args.checkpoint, device)
    train, dev = ft.training_split(args.cityscapes_root)
    group, out = args.group, args.output
    plan = PLANS[group]
    if args.smoke:
        train, dev = train[:4], dev[:2]
        plan = dict.fromkeys(plan, 1)
    out.mkdir(parents=True, exist_ok=False)
    models = {k: setup(base, k, n) for k, n in plan.items()}
    meta = dict(run=out.name, model="pidnet-s", plan=plan, seed=ft.SEED,
                command=sys.argv, split="dev", city="bremen", smoke=args.smoke,
                train_images=len(train), dev_images=len(dev), train_batch_size=args.batch_size,
                batch_size=1, warmup=10, align_corners=True, preproc_device="gpu",
                precision="FP32 (TF32 disabled)", save_preds=False, git_revision=os.getenv("SEG_COMMIT"),
                input_sha256=CHECKPOINT_HASH, pidnet_revision=PIDNET_REV, source_hashes=SOURCE_HASHES,
                script_sha256=digest(Path(__file__)), slurm_job_id=os.getenv("SLURM_JOB_ID"),
                image=os.getenv("SEG_IMAGE"), gpu_name=torch.cuda.get_device_name(),
                python=platform.python_version(), torch=torch.__version__, cuda_runtime=torch.version.cuda,
                parameters={k:sum(p.numel() for p in m.parameters() if p.requires_grad)
                            for k,(m,_,_) in models.items()})
    if group == "combined":
        meta.update(inside_and_ring=COMBINED, ring_radius=2, schedule="cosine",
                    head_lr=0.001, backbone_lr=0.0001, bn_running_stats="fixed")
    ft.save_json(out / "config.json", meta)
    loader = DataLoader(AreaImages(train), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(ft.SEED), num_workers=args.workers,
                        persistent_workers=args.workers > 0, prefetch_factor=1 if args.workers else None,
                        pin_memory=True)
    mean = torch.tensor(ft.bench.IMAGENET_MEAN, device=device)
    std = torch.tensor(ft.bench.IMAGENET_STD, device=device)
    results = {}
    for epoch in range(1, max(plan.values()) + 1):
        start = time.monotonic()
        totals = {k:0. for k in plan if epoch <= plan[k]}
        torch.cuda.reset_peak_memory_stats()
        for step, (rgb, y, area) in enumerate(loader, 1):
            x = F.interpolate(rgb.to(device).permute(0,3,1,2).float(), ft.HW,
                              mode="bilinear", align_corners=False, antialias=True)
            x.div_(255).sub_(mean).div_(std)
            y, area = y.to(device).long(), area.to(device)
            if torch.rand(()).item() < 0.5:
                x, y, area = x.flip(-1), y.flip(-1), area.flip(-1)
            weights = maps(y, area, group)
            for arm in totals:
                model, opt, _ = models[arm]
                opt.zero_grad(set_to_none=True)
                logits = F.interpolate(model(x), ft.HW, mode="bilinear", align_corners=True)
                ce = F.cross_entropy(logits, y, ignore_index=255, reduction="none")
                w = weights[arm]
                loss = (ce * w).sum() / w.sum().clamp_min(1)
                if not torch.isfinite(loss):
                    raise FloatingPointError(arm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                opt.step()
                totals[arm] += loss.item()
            if step == 1 or step % 100 == 0 or step == len(loader):
                record = dict(epoch=epoch, step=step, steps=len(loader),
                              seconds=round(time.monotonic()-start, 2),
                              peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                              loss={k:v/step for k,v in totals.items()},
                              lr={k:[g["lr"] for g in models[k][1].param_groups] for k in totals})
                print(json.dumps(record), flush=True)
                with (out/"train.jsonl").open("a") as log:
                    log.write(json.dumps(record)+"\n")
        for arm in totals:
            model, opt, scheduler = models[arm]
            if scheduler:
                scheduler.step()
            if epoch not in (5, 10, 20) and epoch != plan[arm]:
                continue
            if torch.equal(model.final_layer.conv2.weight, base.final_layer.conv2.weight):
                raise RuntimeError(f"No update in {arm}")
            if arm in COMBINED and torch.equal(model.conv1[0].weight, base.conv1[0].weight):
                raise RuntimeError(f"Frozen backbone in {arm}")
            tag = f"{arm}_epoch{epoch}"
            path = out / f"{tag}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            info = dict(meta, epoch=epoch, treatment=arm, checkpoint=str(path),
                        checkpoint_sha256=digest(path))
            score(model, dev, out, tag, device, info, results)
    # Re-score existing checkpoints because the original sweep lacked precision.
    if group == "boundary" and not args.smoke:
        sweep = out.parent / "pidnet-s_37579_sweep"
        for arm in ("w1", "w4", "w8"):
            path = sweep / f"{arm}_epoch5.pt"
            summary = sweep / f"dev_{arm}_epoch5" / "summary.json"
            if not path.exists() or not summary.exists():
                print("Reference unavailable", path, flush=True)
                continue
            sha = digest(path)
            if sha != json.loads(summary.read_text())["provenance"]["checkpoint_sha256"]:
                print("Reference hash mismatch, skipping", path, flush=True)
                continue
            base.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            info = dict(meta, epoch=5, treatment=arm, checkpoint=str(path),
                        checkpoint_sha256=sha, source_job=37579)
            score(base, dev, out, f"reference_{arm}", device, info, results)
    ft.save_json(out/"complete.json", {"evaluations":list(results)})
    print("Complete", out)


if __name__ == "__main__":
    main()
