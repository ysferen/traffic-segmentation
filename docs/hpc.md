# PIDNet-S on Ultramarine

## Full-network weighting study

From the idle HPC checkout run

```bash
cd ~/tesla/repo && git pull --ff-only && python3 -B scripts/hpc/submit.py combined
```

One GPU job runs a four-frame check first. Six independent PIDNet-S copies
then share each batch of two frames, with sequential optimizer steps on the GPU.
The inside and outer-ring multipliers are (4,1), (8,1), (8,2), (8,4), (8,8)
and (4,2). Ring 1 means ordinary background loss. All use the same two-pixel
outer region as the boundary study. Ignore labels receive no weight.

All inference parameters update for ten epochs with fixed BN running statistics.
The cosine schedule starts at 0.001 for fusion and head and 0.0001 elsewhere.
Use the previous depth study's full_epoch5 and full_epoch10 as matched 1×
controls. Compare each checkpoint only with the corresponding epoch.
The job evaluates Bremen only. Read comparison.json and check complete.json
in `../runs/pidnet-s_JOBID_combined/` for all twelve evaluations.
Allow 1 GiB free for the smoke and study checkpoints and logs.

## Parallel PIDNet-S studies

From an idle checkout run `cd ~/tesla/repo && git pull --ff-only && python3 -B scripts/hpc/submit.py both`.
This requests two independent jobs, one GPU each for up to four hours each.
The scheduler decides whether they overlap. If only one succeeds, use
`boundary` or `depth` in place of `both` to submit only the missing job.
Keep the checkout unchanged while either is queued or running.

Each job runs a four-image smoke check before training. Results are in
`../runs/pidnet-s_JOBID_GROUP/`. Require `complete.json` and read `comparison.json`.
Both use the existing 2,659 training frames and evaluate on 316 Bremen frames only.

- **boundary** updates fusion and head for five epochs at LR 0.001. Small VRUs
  receive 8×. A two-pixel outer ring on the 512×1024 label grid receives 2×,
  4× or 8× using square dilation. Other VRU pixels and ignored regions are
  excluded from the ring. The fourth arm uses no ring and weights all labeled
  VRU instances by `1 + 7 / (1 + (native_area / 1024)^2)`. Existing epoch-five
  1×, 4× and 8× checkpoints from job 37579 are re-scored when available.
- **depth** uses unweighted cross-entropy. Fusion and head use LR 0.001.
  Additional parameters use LR 0.0001. All rates decay by cosine over each
  arm's duration. Head plus fusion runs 20 epochs. Partial adds the three
  stage-five branches and SPP for 10 epochs. Full updates all inference
  model parameters for 10 epochs. Batch normalization running statistics stay
  fixed. Evaluate at epochs 5, 10 and 20 where applicable. The different
  cosine schedules mean these comparisons also reflect learning rate changes.

## Overnight transfer experiment

From an idle checkout run `cd ~/tesla/repo && git pull --ff-only && bash scripts/hpc/overnight.sh`.
The array uses at most one GPU at once, up to two hours per task. Keep the checkout
unchanged until all tasks finish. Task numbers 0–2 are PIDNet-S/M/L and 3–5 are
GCNet-S/M/L. Pass a task number to the launcher to retry only that model.
If the GCNet archive is missing only PIDNet is queued. To submit the remaining tasks,
set `SEG_CACHE` to the trusted directory containing the previous benchmark's
`gcnet-pkgs.tar` and run `bash scripts/hpc/overnight.sh gcnet`.

Each task checks four train and two development frames before the full comparison.
The full run evaluates the original and fixed 1×, 4× and 8× arms at epoch five on
500 validation images at 512×1024. PIDNet-S reuses job 37579 if available.
PIDNet updates fusion and head. GCNet updates the main decode head only, then
checks deployment conversion of the frozen backbone. GCNet .pt outputs contain
decode-head weights only and require the matching original checkpoint.
The 8× arm is primary and 4× exploratory. No validation-based selection.

Use `../runs/transfer-JOBID/MODEL/complete.json` to verify completion.
Full summaries include pixel confusion matrices, per-class precision and recall,
false positives and instance recall thresholds. The separate smoke folder is
excluded from reporting. Use dedicated isolated jobs for latency claims.

## Weight sweep after job 37574

From the idle checkout on Ultramarine, run

```bash
cd ~/tesla/repo && git pull --ff-only && python3 -B scripts/hpc/submit.py sweep
```

One allocation runs a six-arm smoke check, then starts from the original weights.
All arms share the same 2,659 training frames, batches and flips. Loss weights are
1, 2, 4, 8, 16 and 32. Each arm saves checkpoints at epochs 2, 5 and 10. Allow
at least 1 GiB of free quota. Only the 316 Bremen frames are scored in this job.

In `../runs/pidnet-s_JOBID_sweep/`, check `complete.json` before reporting.
`comparison.json` contains the pretrained reference and 18 development results.
`selection.json` names the checkpoint with the fewest complete misses among
those within 0.5 mIoU points of or above the same-epoch control. Ties favor
higher mIoU, then lower weight, then earlier epoch. The control can win.
Treat the margin as an experimental choice. Inspect per-class IoU and the
below-5% miss rates in each summary before interpreting the result. Official
validation of the selected checkpoint and matched control is a separate step.

Submit from a dedicated clone on the login node. The training job uses one GPU, eight CPU cores and 32 GiB of RAM in the batch partition for up to four hours. Like VideoQA it uses the local Pyxis image at `~/containers/pytorch_24.03.sqsh` and separate sibling directories for logs and runs. No pip install or model download occurs during the job.

## Clone once

With GitHub access already configured for the private repository, run these commands on the cluster.

```bash
mkdir -p ~/traffic-segmentation
cd ~/traffic-segmentation
git clone https://github.com/ysferen/traffic-segmentation.git repo
cd repo
```

If the cluster only has VideoQA's repository-specific key, create a separate read-only deploy key instead. Run this block on the cluster and add the printed **public** key to [the private repository's deploy keys](https://github.com/ysferen/traffic-segmentation/settings/keys/new). Leave write access unchecked.

```bash
mkdir -p ~/.ssh ~/traffic-segmentation
key="$HOME/.ssh/traffic_segmentation_deploy"
test -e "$key" || ssh-keygen -t ed25519 -N '' -C traffic-segmentation-hpc -f "$key"
cat "$key.pub"
```

After adding the key, clone with the SSH URL.

```bash
cd ~/traffic-segmentation
git clone -c core.sshCommand="ssh -i $HOME/.ssh/traffic_segmentation_deploy -o IdentitiesOnly=yes" git@github.com:ysferen/traffic-segmentation.git repo
cd repo
```

## Submit

```bash
cd ~/traffic-segmentation/repo
python3 -B scripts/hpc/submit.py train
```

The command checks inputs before calling Slurm and prints the job ID, monitoring command and result path. Use `check` in place of `train` for input checks only, or `smoke` for a short GPU job. The full job includes the smoke test. It starts training from the original weights only if the smoke test passes. Once a job ID is printed you can disconnect. Keep the checkout unchanged while queued or running. For subsequent updates use `git pull --ff-only` when idle.

## If input checks fail

The helper searches up to five levels below your home directory. It verifies the PIDNet source files and checkpoint against the local experiment's hashes, checks both splits and requires instance labels. To narrow the search or use scratch storage, set the relevant variables to absolute directories before submitting again. Example layout under `~/traffic-segmentation` follows.

```bash
export SEG_DATA="$HOME/traffic-segmentation/cityscapes"
export SEG_PIDNET="$HOME/traffic-segmentation/PIDNet"
export SEG_WEIGHTS="$HOME/traffic-segmentation/checkpoints"
export SEG_IMAGE="$HOME/containers/pytorch_24.03.sqsh"
python3 -B scripts/hpc/submit.py check
```

- `SEG_DATA` contains `leftImg8bit` and `gtFine`, each with `train` and `val`. Double nesting is accepted. A validation-only upload is insufficient. Training requires the original `labelIds` and `instanceIds` PNGs. If missing, stage the licensed train and val splits privately, outside the Git checkout. Check quota first.
- `SEG_WEIGHTS` contains `PIDNet_S_Cityscapes_val.pt`. Reuse the checkpoint from the earlier benchmark.
- `SEG_PIDNET` contains `models/pidnet.py`. If the upstream source is missing, use a fresh directory as shown below.

```bash
git clone https://github.com/XuJiacong/PIDNet.git ~/traffic-segmentation/PIDNet
git -C ~/traffic-segmentation/PIDNet checkout --detach 4c158cf24ce432f0a8cb43364fae38d93cee0dc3
```

## Results and interpretation

```bash
cd ~/traffic-segmentation/repo
squeue -u "$USER"
# Replace 12345 with the printed job ID
job=12345
tail -n 40 "../logs/pidnet-$job.log"
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed
cat "../runs/pidnet-s_${job}_paired/comparison.json"
```

Check for `complete.json` in the paired directory. Partial comparisons are written as each evaluation finishes. The `_smoke` directory is only an execution check. A fresh submission gets a new directory.

The pilot tests whether increasing the training loss on small road users reduces complete misses at 512×1024. Both arms start from the same Cityscapes PIDNet-S checkpoint, freeze batch normalization statistics and update only the fusion and final segmentation layers. They share shuffled batches, flips and two fixed epochs with SGD. The control uses ordinary cross-entropy. The other arm weights sampled pixels from person, rider, motorcycle and bicycle instances smaller than 1,024 native pixels by 8. The multiplier is an experimental choice. Loss targets are subsampled at half resolution, so very small instances can disappear from supervision.

The job trains on 2,659 training images and holds out the 316 Bremen frames for diagnostics. Pretraining may already have seen those frames. The fixed final checkpoints and original model are evaluated on the same 500 official validation images with native-resolution scoring. Read the three `val_*` rows for mIoU and complete misses over the same small road user count. Compare weighted training against both ordinary training and the original checkpoint. One seed is exploratory. Do not use timing from this training allocation as a controlled speed comparison.

## Final PIDNet-S validation

From `~/tesla/repo`, run `git pull --ff-only && python3 -B scripts/hpc/submit.py final`.
Keep the epoch-10 checkpoints and their matching development summaries under
`../runs/pidnet-s_37693_depth` and `../runs/pidnet-s_37695_combined`. The launcher
checks their hashes before submission and again inside the container.

One GPU evaluates pretrained, full 1×, 4×, 8× and 8× with an 8× outer ring.
Ring weight 1 leaves surrounding pixels at ordinary weight. All five variants use
the same 500 official validation images at 512×1024, 768×1536 and 1024×2048.
Use 512×1024 as the primary comparison because training used that size.
The other sizes measure transfer across resolutions. No training runs here.

Look in `../runs/pidnet-s_JOBID_final/`. Treat `comparison.json` as partial until
`complete.json` exists. Each variant has a summary, per-image logs and three
prediction folders. Keep all 7,500 masks on the cluster for panel selection.
