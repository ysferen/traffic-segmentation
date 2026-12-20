"""Fixed five-epoch cross-architecture comparison. No validation-based selection."""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

import torch
import finetune_pidnet as ft
import eval_benchmark_v2 as bench
from pidnet_inputs import check_source, digest, CHECKPOINT_HASH

HASHES = {
    "pidnet-s": CHECKPOINT_HASH,
    "pidnet-m": "47f7ee7e1790d235dbd4d9630a5ed24fc3422d09899f038d17ac62b75526a507",
    "pidnet-l": "276679c2976642d7982fc40ea85df083c69825f43420a6ff0e69ee319075a806",
    "gcnet-s": "93a90f799bf9dbb3acfea7990d54486eef4b8009a50357d1dbac0f33fbf85a5d",
    "gcnet-m": "d49e0d64b4eef4b4ec2f53451865d86b752b32cedf07bc4fe358c6eb223e1a7c",
    "gcnet-l": "e34df932c5e2b13eaf6838390813a6c21b32452d777fe0101b4165b00cbafbd5",
}
ARMS = {"w1": 1, "w4": 4, "w8": 8}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=HASHES)
    p.add_argument("--data", type=Path, default=Path("/cityscapes"))
    p.add_argument("--weights", type=Path, default=Path("/weights"))
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.batch_size, args.sweep = 2, True
    args.epochs = 1 if args.smoke else 5
    args.save_epochs = [args.epochs]
    name, out = args.model, args.output
    gc = name.startswith("gcnet")
    device = torch.device("cuda:0")
    torch.manual_seed(ft.SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    rows, dev = ft.training_split(args.data)
    if args.smoke:
        rows, samples = rows[:4], dev[:2]
    else:
        samples = bench.discover_cityscapes_val(str(args.data))
        if (len(samples) != 500 or len({r["id"] for r in samples}) != 500
                or any(not r["instance"] for r in samples)
                or {r["id"] for r in samples} & {r["id"] for r in rows + dev}):
            raise ValueError("Invalid validation split")
    path = args.weights / (f"{name}_cityscapes.pth" if gc else
                           f"PIDNet_{name[-1].upper()}_Cityscapes_val.pt")
    if digest(path) != HASHES[name]:
        raise ValueError(f"Unexpected checkpoint: {path}")
    if gc:
        base = bench.load_gcnet(name, str(args.repo), "", str(path), device, skip_deploy=True).model
        sources = [args.repo / bench.GCNET_DEFAULT_CONFIGS[name],
                   args.repo / "mmsegmentation/mmseg/models/backbones/gcnet.py",
                   args.repo / "mmsegmentation/mmseg/models/decode_heads/gcnet_head.py"]
    else:
        check_source(args.repo)
        sys.path.insert(0, str(args.repo.resolve()))
        from models.pidnet import get_pred_model
        base = get_pred_model(name, 19)
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        base.load_state_dict({k: state["model." + k] for k in base.state_dict()}, strict=True)
        base.to(device)
        sources = [args.repo / "models" / f for f in ft.SOURCE_HASHES]
    base.eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(run=out.name, model=name, command=sys.argv, gpu_name=torch.cuda.get_device_name(),
                slurm_job_id=os.getenv("SLURM_JOB_ID"), git_revision=os.getenv("SEG_COMMIT"),
                image=os.getenv("SEG_IMAGE"), python=platform.python_version(), torch=torch.__version__,
                source_hashes={f.name: digest(f) for f in sources}, input_sha256=HASHES[name],
                cuda_runtime=torch.version.cuda, batch_size=1, warmup=10, train_batch_size=2,
                seed=ft.SEED, epochs=args.epochs, loss_multipliers=ARMS, align_corners=not gc,
                precision="FP32 (TF32 disabled)", preproc_device="gpu", save_preds=False,
                trainable_modules=["decode_head.head", "decode_head.conv_seg"] if gc else ["dfm","final_layer"],
                split="smoke" if args.smoke else "val", train_images=len(rows), lr=0.001,
                momentum=0.9, weight_decay=0.0005, reuse=str(args.reuse) if args.reuse else None)
    ft.save_json(out / "config.json", meta)
    if args.reuse:
        old = json.loads((args.reuse / "config.json").read_text())
        if (name != "pidnet-s" or args.smoke or old["model"] != name or
                old["input_sha256"] != HASHES[name] or not (args.reuse / "complete.json").exists()):
            raise ValueError("Invalid reuse source")
    else:
        for _ in ft.train_models(base, rows, args, out, device, ARMS):
            pass
    if gc:
        info = bench._try_convert_gcnet_to_deploy(base, device, False)
        if not info["reparameterized"] or not info["max_abs_diff"] < 0.001:
            raise ValueError(f"Deployment check failed: {info}")
        meta["deploy_info"] = info
    reports = {}
    for arm in ["pretrained", *ARMS]:
        checkpoint = path
        if arm != "pretrained":
            checkpoint = (args.reuse or out) / f"{arm}_epoch{args.epochs}.pt"
            sha = digest(checkpoint)
            if args.reuse:
                old_info = json.loads((args.reuse / f"dev_{arm}_epoch5/summary.json").read_text())
                if sha != old_info["provenance"]["checkpoint_sha256"]:
                    raise ValueError("Sweep checkpoint mismatch")
            target = base.decode_head if gc else base
            target.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        info = dict(meta, treatment=arm, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))
        reports[arm] = ft.evaluate(base, samples, out / arm, device, info)
        ft.save_json(out / "comparison.json", reports)
    ft.save_json(out / "complete.json", {"arms": list(reports)})
    print("Complete", out)


if __name__ == "__main__":
    main()
