"""Fixed PIDNet-S validation in the project container. No optimizer or training."""
import json
import os
from pathlib import Path
import platform
import sys

import torch

import eval_benchmark_v2 as bench
from finetune_pidnet import load_base, save_json
from pidnet_inputs import CHECKPOINT_HASH, PIDNET_REV, SOURCE_HASHES, WEIGHT_NAME, final_checkpoints


def checked_report(folder, size, ids, result):
    log = folder / f"pidnet-s_{size}_per_image.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    masks = {p.stem for p in (folder / "preds" / size).glob("*.png") if p.stat().st_size}
    if (result["num_images"] != len(ids) or [r["id"] for r in rows] != ids
            or masks != set(ids)):
        raise ValueError(f"Unexpected images or predictions in {folder} at {size}")
    count = sum(r["small_vru_total"] for r in rows)
    missed = sum(r["small_vru_zero_recall"] for r in rows)
    if count != 2333:
        raise ValueError(f"Expected 2333 small road users, found {count}")
    person = result["per_class_pixels"]["person"]
    return dict(images=len(ids), mIoU_pct=result["mIoU_pct"], missed=missed,
                small_vru=count, miss_pct=round(100 * missed / count, 4),
                person_precision=person["precision_pct"], person_recall=person["recall_pct"],
                person_fp=person["false_positive"], person_iou=result["per_class_IoU_pct"]["person"],
                small_person_recall=result["instance_area_recall"]["person:small"][
                    "mean_instance_pixel_recall_pct"])


def main(runs=Path("/runs"), data=Path("/cityscapes"), repo=Path("/pidnet"),
         weights=Path("/weights")):
    job = os.environ["SLURM_JOB_ID"]
    out = runs / f"pidnet-s_{job}_final"
    checkpoints = final_checkpoints(runs)
    samples = bench.discover_cityscapes_val(str(data))
    ids = [row["id"] for row in samples]
    if len(ids) != 500 or len(set(ids)) != 500 or not all(row["instance"] for row in samples):
        raise ValueError("Expected 500 unique annotated Cityscapes validation frames")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    base = weights / WEIGHT_NAME
    model = load_base(repo, base, device)
    out.mkdir()
    meta = dict(run=out.name, model="pidnet-s", split="val", command=sys.argv,
                slurm_job_id=job, git_revision=os.environ["SEG_COMMIT"], image=os.environ["SEG_IMAGE"],
                gpu_name=torch.cuda.get_device_name(), python=platform.python_version(),
                torch=torch.__version__, cuda_runtime=torch.version.cuda, pidnet_revision=PIDNET_REV,
                source_hashes=SOURCE_HASHES, batch_size=1, precision="FP32 (TF32 disabled)",
                preproc_device="gpu", warmup=10, align_corners=True, save_preds=True)
    comparison = {}
    for name, (path, sha) in {"pretrained": (base, CHECKPOINT_HASH), **checkpoints}.items():
        if name != "pretrained":
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        wrapper = bench.PIDNetWrapper(model.eval(), "pidnet-s")
        folder = out / name
        folder.mkdir()
        provenance = dict(meta, treatment=name, checkpoint=str(path), checkpoint_sha256=sha)
        results = {}
        comparison[name] = {}
        for height in (512, 768, 1024):
            hw = (height, 2 * height)
            size = f"{height}x{2 * height}"
            print(name, size, flush=True)
            result = bench.evaluate_resolution(wrapper, samples, hw, device, folder,
                                               warmup_iters=10, align_corners=True,
                                               save_preds=True, preproc_device="gpu")
            comparison[name][size] = checked_report(folder, size, ids, result)
            results[size] = result
            save_json(folder / "summary.json", dict(provenance=provenance, results=results))
            save_json(out / "comparison.json", comparison)
    save_json(out / "complete.json", dict(run=out.name, variants=list(comparison),
                                          resolutions=list(results), images_per_evaluation=len(ids)))
    print("Complete", out)


if __name__ == "__main__":
    main()
