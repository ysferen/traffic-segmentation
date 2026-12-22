# Reducing small road user misses in real-time semantic segmentation

How much does a segmentation network miss when a pedestrian occupies only a few hundred pixels? This repository evaluates PIDNet and GCNet on Cityscapes and tests a training-time change that gives small road users more weight in the loss.

**At 512 × 1024, PIDNet-S missed 638 of 2,333 small road users with 8× weighting, down from 960 with ordinary fine-tuning.** That is a 33.5% relative reduction in complete misses. Mean IoU fell by 0.25 percentage points and person precision fell by 7.08 points. The network and its inference operations stayed the same.

[Quick start](#quick-start) · [Training](#training) · [Evaluation commands](docs/commands.md) · [Slurm guide](docs/hpc.md) · [References](#references)

## What counts as a miss?

A **small road user** is an individually annotated person, rider, motorcycle or bicycle with fewer than 1,024 pixels in the original 1024 × 2048 label map. Group labels are excluded. A **complete miss** means the model assigned the correct class to zero pixels of that instance. One correct pixel is enough to avoid a complete miss, so we also measure how much of each instance the model recovers.

We fine-tuned on 2,659 Cityscapes training images and reserved 316 training images from Bremen for development. All results below use the same **500 official validation images**. We did not submit predictions to the official test server. The original pretrained networks may have seen Bremen.

## Results

### PIDNet-S with full fine-tuning

All fine-tuned variants started from the same pretrained checkpoint. We updated all inference parameters for ten epochs at 512 × 1024 and held batch normalization running statistics fixed. The 1× row isolates the effect of ordinary fine-tuning.

| Training | Complete misses | Miss rate | mIoU | Person precision | Person recall |
|---|---:|---:|---:|---:|---:|
| Pretrained, no updates | 1,036 | 44.41% | 70.01% | 79.88% | 85.36% |
| Standard 1× | 960 | 41.15% | **72.13%** | **83.39%** | 87.42% |
| 4× | 761 | 32.62% | 72.06% | 79.62% | 89.42% |
| 8× | **638** | **27.35%** | 71.88% | 76.31% | **90.60%** |
| 8× with 8× outer ring | 728 | 31.20% | 72.05% | 80.00% | 88.94% |

Mean intersection over union (mIoU) uses the accumulated 19-class confusion matrix. Precision and recall measure person pixels across all sizes. Complete misses count instances across all four road-user classes.

- **Recovery.** Compared with 1×, 8× recovered 330 previously missed instances and introduced eight new misses.
- **Boundary trade-off.** Adding the ring reduced false-positive person pixels from 3,350,096 to 2,649,727 (20.9%) relative to 8× alone, at the cost of 90 additional misses. The simpler 4× setting achieved similar precision.
- **Resolution.** The lowest miss rate did not always coincide with the highest mIoU. At native resolution the pretrained model retained a 2.30-point mIoU advantage over 8×.

| Input height × width | Pretrained | Standard 1× | 4× | 8× | 8× with ring |
|---|---:|---:|---:|---:|---:|
| 512 × 1024 | 44.41% | 41.15% | 32.62% | **27.35%** | 31.20% |
| 768 × 1536 | 29.36% | 28.16% | 21.56% | **18.99%** | 20.45% |
| 1024 × 2048 | 21.73% | 20.15% | 15.13% | **13.03%** | 14.23% |

Each cell is the complete miss rate. We upsampled logits to native label resolution before taking the highest-scoring class.

### Transfer across six models

This separate five-epoch experiment froze the backbones. PIDNet updated its fusion and prediction layers. GCNet updated the main decode head. All models used 512 × 1024 inputs.

| Model | Pretrained miss rate | 1× miss rate | 8× miss rate | 1× mIoU | 8× mIoU |
|---|---:|---:|---:|---:|---:|
| GCNet-S | 57.52% | 52.76% | 35.75% | 69.29% | 68.98% |
| GCNet-M | 51.56% | 48.26% | 31.25% | 72.45% | 72.13% |
| GCNet-L | 51.82% | 48.52% | 31.98% | 73.14% | 72.86% |
| PIDNet-S | 44.41% | 42.95% | 29.06% | 71.76% | 71.46% |
| PIDNet-M | 44.02% | 42.13% | 29.32% | 73.27% | 72.99% |
| PIDNet-L | 41.92% | 38.71% | 25.20% | 75.03% | 74.66% |

With equal weight per model, 8× reduced the mean miss rate by **15.13 percentage points** relative to 1× and reduced mIoU by 0.31 points. The share of small instances with at least half their pixels correctly classified rose from 36.66% to 54.79%.

The 95% paired bootstrap interval for the mean miss-rate reduction was 13.79–16.56 points (10,000 image resamples). It measures image sampling uncertainty with fixed models. Both studies used a single training seed and reused validation frames. Neither establishes performance in new cities or across training seeds.

## Method

For valid pixels Ω, the normalized weighted cross-entropy is

$$
\mathcal{L} = -\frac{\sum_{i\in\Omega} w_i \log p_i(y_i)}{\sum_{i\in\Omega} w_i}.
$$

Here $p_i(y_i)$ is the predicted probability of the true class. We measure instance area before subsampling labels. Pixels of small road users receive weight 1, 4 or 8. Other valid pixels receive weight 1 unless the ring is enabled. The ring assigns weight 8 to a two-pixel neighborhood outside small instances on the training grid, excluding other road-user pixels and ignored labels. See [weight maps and optimizer groups](scripts/study.py).

## Quick start

The commands below use Bash, Python 3.11 and an NVIDIA GPU. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CUDA environment first. The local baseline used PyTorch 2.6.0 with CUDA 12.6.

```bash
git clone https://github.com/ysferen/traffic-segmentation.git
cd traffic-segmentation
python -m pip install numpy pillow matplotlib
git clone https://github.com/XuJiacong/PIDNet.git PIDNet
git -C PIDNet checkout --detach 4c158cf24ce432f0a8cb43364fae38d93cee0dc3
```

Obtain the [Cityscapes data](https://www.cityscapes-dataset.com/downloads/) and the Cityscapes PIDNet-S checkpoint from [PIDNet](https://github.com/XuJiacong/PIDNet). Keep both outside this repository. Set the paths to your local copies. The dataset root must contain `leftImg8bit` and `gtFine`. Include instance IDs for miss metrics.

```bash
export CITYSCAPES=/path/to/cityscapes
export WEIGHTS=/path/to/checkpoints
python -B scripts/eval_benchmark_v2.py \
  --model pidnet-s --pidnet-repo ./PIDNet --align-corners \
  --checkpoint "$WEIGHTS/PIDNet_S_Cityscapes_val.pt" \
  --cityscapes-root "$CITYSCAPES" --device cuda:0 --preproc-device gpu \
  --resolutions 512x1024 --limit 1 --save-preds
```

This checks one frame. For full validation, use `--limit 500 --resolutions 512x1024 768x1536 1024x2048`. Check the 500 unique image IDs per resolution in the per-image JSONL files and inspect `summary.json` under `runs/local/`. Use `--align-corners` only for PIDNet.

For GCNet, clone [GCNet](https://github.com/gyyang23/GCNet) into `./GCNet` and install its bundled MMSegmentation dependencies. See [environment notes and PowerShell examples](docs/commands.md) for the MMCV compatibility change, checkpoint names, deployment checks and visualization commands.

## Training

Training requires the full Cityscapes train and validation splits with semantic and instance labels. From the repository root, use a fresh output directory for each run.

```bash
# Ten-epoch PIDNet-S depth study, including the full-network 1× control
python -B scripts/study.py depth --pidnet-repo ./PIDNet \
  --checkpoint "$WEIGHTS/PIDNet_S_Cityscapes_val.pt" \
  --cityscapes-root "$CITYSCAPES" --output runs/local/depth

# Six full-network weighting configurations
python -B scripts/study.py combined --pidnet-repo ./PIDNet \
  --checkpoint "$WEIGHTS/PIDNet_S_Cityscapes_val.pt" \
  --cityscapes-root "$CITYSCAPES" --output runs/local/combined

# Five-epoch transfer comparison for one model, including validation
python -B scripts/transfer.py pidnet-s --repo ./PIDNet \
  --data "$CITYSCAPES" --weights "$WEIGHTS" --output runs/local/transfer-s
```

Add `--smoke` and choose a separate output path for a small execution check. The depth study also runs a 20-epoch head-only arm. Both study commands score Bremen only. Use `complete.json` to check completion and `comparison.json` to inspect metrics.

The [Slurm guide](docs/hpc.md) covers the weight sweep, boundary ablations and six-model array. The [final evaluation](scripts/final_eval.py) expects the original container mounts and [fixed checkpoint paths](scripts/pidnet_inputs.py). For new runs, point those paths at your own depth and combined outputs, retaining the matching development summaries for hash checks. The repository excludes images, model weights, prediction masks and raw logs.

## References

- Cordts et al. [The Cityscapes Dataset for Semantic Urban Scene Understanding](https://openaccess.thecvf.com/content_cvpr_2016/html/Cordts_The_Cityscapes_Dataset_CVPR_2016_paper.html). CVPR 2016.
- Xu, Xiong and Bhattacharyya. [PIDNet: A Real-Time Semantic Segmentation Network Inspired by PID Controllers](https://openaccess.thecvf.com/content/CVPR2023/html/Xu_PIDNet_A_Real-Time_Semantic_Segmentation_Network_Inspired_by_PID_Controllers_CVPR_2023_paper.html). CVPR 2023.
- Yang et al. [Golden Cudgel Network for Real-Time Semantic Segmentation](https://arxiv.org/abs/2503.03325). CVPR 2025.

To cite this implementation, use [CITATION.cff](CITATION.cff) and include the commit you ran. The validation results above come from the experiments in this repository.

## License

The original code and documentation are available under the [MIT License](LICENSE). Cityscapes data, third-party model implementations and checkpoints remain subject to their respective terms.
