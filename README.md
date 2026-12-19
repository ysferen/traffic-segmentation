# Traffic segmentation

How much speed do GCNet and PIDNet gain at lower input resolutions, and which small road users do they miss? This study compares pretrained S, M and L variants on Cityscapes validation images using an NVIDIA GTX 1060 and an A40.

**Start here** · [Fine-tune PIDNet-S on HPC](docs/hpc.md) · [Run a benchmark](docs/commands.md) · [Find results and check coverage](runs/README.md) · [Questions before the next phase](AGENTS.md#open-questions)

The saved local PIDNet-S selection covers **five images**. Use the [run index](runs/README.md#local-pidnet-s) to identify the two complete runs before building a table.

## Workspace map

| Location | Contents |
| --- | --- |
| [scripts/](scripts/) | Current evaluator and failure visualizer, with the container launcher in `hpc/` and the older evaluator in `legacy/` |
| [GCNet/](GCNet/) and [PIDNet/](PIDNet/) | Independent Git checkouts used by the evaluator |
| [data/](data/) | Windows shortcut to external Cityscapes data and six checkpoints |
| [runs/](runs/README.md) | Local runs, selected local and HPC snapshots, and GPU telemetry |
| [docs/](docs/) | [Commands](docs/commands.md) and [historical notes](docs/history/) |

Run commands from this directory. The [shared repository](https://github.com/ysferen/traffic-segmentation) carries shared scripts and instructions. Model checkouts, archived notes, data and run artifacts stay local or on the cluster. Links to those resources require a populated workspace.

## Paths that changed

The Python entry points moved from the root into `scripts/` and `scripts/legacy/`. The former `sc.txt` commands are in [docs/commands.md](docs/commands.md). The launcher moved to [scripts/hpc/](scripts/hpc/) and expects `/work/scripts/eval_benchmark_v2.py`. The [run index](runs/README.md) maps the previous result locations to their new paths.
