# Working on traffic segmentation

The current benchmark evaluates pretrained GCNet and PIDNet on Cityscapes validation data. Keep the existing inference baseline reproducible while investigating speed, memory, segmentation quality and missed small road users. Start with the [workspace map](README.md), [commands](docs/commands.md) and [run index](runs/README.md). The November [history](docs/history/) predates the December results.

## Where to work

- Run commands from the workspace root. Change shared evaluation code in [scripts/eval_benchmark_v2.py](scripts/eval_benchmark_v2.py) and panel rendering in [scripts/visualize_failures.py](scripts/visualize_failures.py). Keep the legacy evaluator available for reproducing earlier work.
- Treat `GCNet/` and `PIDNet/` as independent repositories. Check status inside the affected checkout before editing. Keep project-specific logic in the shared scripts where possible. A commit in either checkout excludes the shared files.
- Keep data and checkpoints external. The Windows shortcut in `data/` points to the local assets. Pass the actual directories to Python. Exclude raw images and checkpoints from published artifacts. Use blurred imagery for public panels and check that it is available first.
- Write new runs to `runs/local/` or an explicit output directory. Preserve existing run IDs, summaries, per-image logs, prediction masks and telemetry. Save derived panels under `runs/failure_panels/`.

## Evaluation and verification

1. For path or CLI changes run `python -B scripts/eval_benchmark_v2.py --help` and `python -B scripts/visualize_failures.py --help`. For launcher changes run `bash -n scripts/hpc/run_bench_inside_v2.sh` in Bash and keep LF endings. For inference changes run the [small checks](docs/commands.md#local-checks) on affected families before a sweep.
2. Match the baseline settings for comparisons. Use batch 1, FP32 with TF32 disabled, GPU preprocessing, 10 warm-ups per resolution and inputs of 512×1024, 768×1536 and 1024×2048 (height × width). Use `--align-corners` for PIDNet only. Confirm GCNet deployment conversion in `provenance.deploy_info`. Record any ablation separately.
3. Upsample logits to native label size before argmax. Keep 19 train IDs and ignore 255. Compute dataset mIoU from the accumulated confusion matrix. For instance analysis verify instance masks exist. Small means fewer than 1,024 ground-truth pixels. A complete miss means zero correctly labeled pixels. Keep the below-5% metric separate.
4. Before reporting a sweep, check `summary.json` and 500 matching unique IDs in each resolution's JSONL. Check prediction IDs if masks were requested. Exclude partial runs and duplicate copies. Report forward and end-to-end latency separately by GPU. End-to-end here excludes file reads, scoring and saving.
5. Record the run ID, command, environment, model revisions, local patches and checkpoint identity for new experiments. Distinguish existing artifacts, fresh local checks and remote execution in handoffs.

## Research protocol

- Prioritize a bounded PIDNet-S fine-tuning experiment on small road users. Keep the original checkpoints intact. Use a train-derived development split, and reserve official validation for the fixed comparison.
- Keep upstream repositories, datasets, model weights and run outputs outside version control.

## Open questions

- Does higher loss weight for small road users reduce complete misses relative to ordinary fine-tuning without materially hurting mIoU? Report both results, including regressions.
- Can the [GTX 1060 timings](runs/README.md#local-pidnet-s) be reproduced under comparable clock conditions? Collect telemetry during matched repeats and keep the A40 results separate.
- Was the GCNet index state intentional, and how should its local compatibility change be preserved?

## Concerns

- The selected local PIDNet-S snapshot covers five frames per resolution. The two full runs have different timings. Use the run index to trace both runs and disclose variability. Clock correlation alone cannot establish a cause.
- On 2026-12-19 GCNet's index was empty. Git reported 1,716 staged deletions although all files were present. [The local MMSegmentation version check](GCNet/mmsegmentation/mmseg/__init__.py) raises `MMCV_MAX` from `2.2.0` to `2.3.0`. Recheck status before Git operations and preserve that edit. A blind commit or cleanup could lose work.
- Existing summaries record checkpoint paths, but omit checkpoint hashes and Git revisions. Paths under `/work` describe the original container. Verify inputs and mounts before claiming exact reproduction.
