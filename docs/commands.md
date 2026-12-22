# Running the benchmark

Run from the workspace root so `./GCNet` and `./PIDNet` resolve correctly. The current local setup uses Python 3.11, PyTorch 2.6.0+cu126, NumPy, Pillow and Matplotlib. GCNet also uses its bundled MMSegmentation, MMCV 2.2.0 and MMEngine 0.10.7. The [local compatibility change](../AGENTS.md#concerns) matters when recreating this setup.

## Local checks

In PowerShell, set the path to the directory containing the six weights and the `Cityscapes` folder. Adjust `$assets` on another machine. The v2 evaluator accepts both single and double nesting for `leftImg8bit` and `gtFine`.

```powershell
$assets = 'E:\Projects\Datasets\Computer Vision\Traffic Segmentation'
$city = Join-Path $assets 'Cityscapes'
python -B scripts/eval_benchmark_v2.py --help
python -B scripts/visualize_failures.py --help
```

Run one frame from each family. These commands save masks for inspection. A smoke test only checks execution.

```powershell
$check = @('--cityscapes-root', $city, '--resolutions', '512x1024', '--limit', '1', '--save-preds')
python -B scripts/eval_benchmark_v2.py --model gcnet-s --checkpoint "$assets\gcnet-s_cityscapes.pth" @check
python -B scripts/eval_benchmark_v2.py --model pidnet-s --align-corners --checkpoint "$assets\PIDNet_S_Cityscapes_val.pt" @check
```

## Full validation

Use the same `$assets` and `$city` variables. Define `$sweep` once and run the desired model lines individually. Each line evaluates three resolutions. By default Python uses all discovered pairs, so check that the log says 500 and verify the IDs. The evaluator writes a timestamped folder under `runs/local/`. Add `--save-preds` if you need masks.

```powershell
$sweep = @('--cityscapes-root', $city, '--resolutions', '512x1024', '768x1536', '1024x2048', '--limit', '500', '--device', 'cuda:0', '--preproc-device', 'gpu')
python -B scripts/eval_benchmark_v2.py --model gcnet-s --checkpoint "$assets\gcnet-s_cityscapes.pth" @sweep
python -B scripts/eval_benchmark_v2.py --model gcnet-m --checkpoint "$assets\gcnet-m_cityscapes.pth" @sweep
python -B scripts/eval_benchmark_v2.py --model gcnet-l --checkpoint "$assets\gcnet-l_cityscapes.pth" @sweep
python -B scripts/eval_benchmark_v2.py --model pidnet-s --align-corners --checkpoint "$assets\PIDNet_S_Cityscapes_val.pt" @sweep
python -B scripts/eval_benchmark_v2.py --model pidnet-m --align-corners --checkpoint "$assets\PIDNet_M_Cityscapes_val.pt" @sweep
python -B scripts/eval_benchmark_v2.py --model pidnet-l --align-corners --checkpoint "$assets\PIDNet_L_Cityscapes_val.pt" @sweep
```

For GCNet, check `provenance.deploy_info.reparameterized` in the summary before comparing speed. Measure forward and end-to-end latency separately on each GPU. The latter excludes file reads, scoring and saving.

## Failure panels

Set `$gc` and `$pid` to full validation outputs generated with `--save-preds`. The paths below are examples from the original A40 runs. The visualizer reads RGB from the supplied dataset root. Use panels made with the original images for internal analysis only. Use matching blurred images before sharing publicly.

```powershell
$gc = 'runs/selected/hpc/gcnet-s_37109_20261202-230132'
$pid = 'runs/selected/hpc/pidnet-s_37110_20261202-230142'
python -B scripts/visualize_failures.py --cityscapes-root $city --image-ids frankfurt_000001_014221 --pred "GCNet-S=$gc/preds/512x1024" --pred "PIDNet-S=$pid/preds/512x1024" --out-dir runs/failure_panels/comparison
```

To rank by missed small vulnerable road users, replace `--image-ids frankfurt_000001_014221` with `--rank-jsonl "$gc/gcnet-s_512x1024_per_image.jsonl" --rank-by small_vru_zero_recall --top-k 6`. Use a distinct output folder for each comparison to avoid overwriting panels.

## HPC container

For **fine-tuning**, use the [Slurm submission guide](hpc.md). The instructions below cover the separate inference launcher.

[The Bash launcher](../scripts/hpc/run_bench_inside_v2.sh) runs inside an allocated GPU container. Stage the evaluator under `/work/scripts/`, model checkouts in `/work/GCNet` and `/work/PIDNet`, data in `/work/cityscapes` and weights in `/work/checkpoints`. Mount writable `/work/runs` and `/cache`. GCNet expects a cached package archive or the specified local Python 3.10 MMCV wheel and access to the other dependencies. Keep shell files in LF format.

```bash
# Inside the container, after the mounts are ready
MODEL=pidnet-s LIMIT=5 bash /work/scripts/hpc/run_bench_inside_v2.sh
```

The launcher defaults to five images. Set `LIMIT=500` for the full validation split and `SAVE_PREDS=1` for masks. If the remote evaluator is still at its old location, set `SCRIPT=/work/eval_benchmark_v2.py` explicitly.

## Legacy commands

The [first evaluator](../scripts/legacy/eval_benchmark.py) supports S variants and expects double-nested dataset directories. These preserve the original 500-image GCNet-S and five-image PIDNet-S examples. Keep these results separate from v2.

```powershell
$legacy = @('--cityscapes-root', $city, '--resolutions', '512x1024', '768x1536', '1024x2048')
python -B scripts/legacy/eval_benchmark.py --model gcnet-s --gcnet-config ./GCNet/gcnet-s_4xb3-120k_cityscapes-1024x1024.py --checkpoint "$assets\gcnet-s_cityscapes.pth" --limit 500 @legacy
python -B scripts/legacy/eval_benchmark.py --model pidnet-s --align-corners --checkpoint "$assets\PIDNet_S_Cityscapes_val.pt" --limit 5 @legacy
```
