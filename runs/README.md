# Benchmark run index

These are local artifact paths. The repository distributes code and [aggregate findings](../README.md#results). Generated files remain outside Git.

Use the run ID to trace a result. All six A40 selections cover the full validation split. Five of the six selected local runs do too. **The selected local PIDNet-S run is a smoke test.**

## Where the files went

| Original location | Current location | Contents |
| --- | --- | --- |
| `runs/<model>_local_<timestamp>/` | [local/](local/) | Original GTX 1060 runs, including partial and older experiments |
| `runs/secmeler/local/<id>/` | selected/local/ (`selected/local/`) | Six copies of local runs, preserved as selected |
| `runs/secmeler/hpc/<id>/<id>/` | selected/hpc/ (`selected/hpc/`) | Six A40 jobs with one directory per run |
| `runs/gtx1060_*.csv` | [telemetry/](telemetry/) | GPU clock, power and temperature log |

The local selections match their raw counterparts byte for byte. Count each run once. The table links to full runs with GPU preprocessing and 500 matching image IDs at all three resolutions. PIDNet-S has two local candidates.

| Model | GTX 1060 summary | A40 summary |
| --- | --- | --- |
| GCNet-S | Dec 2, 22:52:09 (`local/gcnet-s_local_20261202-225209/summary.json`) | Job 37109 (`selected/hpc/gcnet-s_37109_20261202-230132/summary.json`) |
| GCNet-M | Dec 2, 22:25:34 (`local/gcnet-m_local_20261202-222534/summary.json`) | Job 37105 (`selected/hpc/gcnet-m_37105_20261202-213951/summary.json`) |
| GCNet-L | Dec 2, 22:37:08 (`local/gcnet-l_local_20261202-223708/summary.json`) | Job 37106 (`selected/hpc/gcnet-l_37106_20261202-214540/summary.json`) |
| PIDNet-S | Dec 3, 00:00:44 (`local/pidnet-s_local_20261203-000044/summary.json`) and 00:17:54 (`local/pidnet-s_local_20261203-001754/summary.json`) | Job 37110 (`selected/hpc/pidnet-s_37110_20261202-230142/summary.json`) |
| PIDNet-M | Dec 2, 21:26:36 (`local/pidnet-m_local_20261202-212636/summary.json`) | Job 37102 (`selected/hpc/pidnet-m_37102_20261202-212714/summary.json`) |
| PIDNet-L | Dec 2, 21:45:08 (`local/pidnet-l_local_20261202-214508/summary.json`) | Job 37104 (`selected/hpc/pidnet-l_37104_20261202-213353/summary.json`) |

## Local PIDNet-S

- Selected snapshot (`selected/local/pidnet-s_local_20261202-205411/summary.json`) has five images per resolution. Exclude it from full-validation comparisons.
- The two December 3 runs above have identical reported mIoU at each resolution. At 512×1024 their median forward times were 21.07 ms and 28.91 ms respectively.
- The 00:17:54 run has per-frame timestamps covered by the telemetry CSV (`telemetry/gtx1060_telemetry_20261203_001745.csv`). Keep both timings visible when discussing repeatability.

## Reading a run

Each complete run has a `summary.json` and one `<model>_<height>x<width>_per_image.jsonl` per resolution. Check `provenance`, `results` and the JSONL IDs before combining runs. Earlier versions lack some fields. Empty directories and folders without summaries are incomplete.

The selected A40 runs also have `preds/<height>x<width>/<image_id>.png` masks, 500 per resolution. Use these local directories when [rendering panels](../docs/commands.md#failure-panels). Paths starting with `/work/runs/` in the original summaries refer to the container. Local selections have no saved masks.
