"""Validate existing HPC assets and submit one PIDNet-S allocation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from pidnet_inputs import WEIGHT_NAME, check_source, check_weights, final_checkpoints


def discover(home):
    """Look only for known project assets near the top of the home directory."""
    candidates = {"SEG_DATA": [], "SEG_PIDNET": [], "SEG_WEIGHTS": []}
    for parent, dirs, names in os.walk(str(home)):
        path = Path(parent)
        if "leftImg8bit" in dirs and "gtFine" in dirs:
            candidates["SEG_DATA"].append(path)
        if "models" in dirs and (path / "models" / "pidnet.py").is_file():
            candidates["SEG_PIDNET"].append(path)
        if WEIGHT_NAME in names:
            candidates["SEG_WEIGHTS"].append(path)
        skip = {"runs", "logs", "cache", "uniform", "node_modules", "leftImg8bit",
                "gtFine", "videos", "containers", "mmsegmentation", "__pycache__"}
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in skip
                         and len(path.relative_to(home).parts) < 5)
    return candidates


def split_dir(root, name, split):
    for path in (root / name / split, root / name / name / split):
        if path.is_dir():
            return path
    raise ValueError(f"Missing {name}/{split} below {root}")


def check_data(root):
    for split, count in (("train", 2975), ("val", 500)):
        images = split_dir(root, "leftImg8bit", split)
        labels = split_dir(root, "gtFine", split)
        keys = [(p.parent.name, p.name[:-len("_leftImg8bit.png")])
                for p in images.glob("*/*_leftImg8bit.png")]
        if len(keys) != count or len({key for _, key in keys}) != count:
            raise ValueError(f"{images} needs {count} unique images, found {len(keys)}")
        if split == "train" and sum(city == "bremen" for city, _ in keys) != 316:
            raise ValueError(f"Expected 316 Bremen development frames in {images}")
        for city, key in keys:
            directory = labels / city
            semantic = directory / f"{key}_gtFine_labelIds.png"
            instance = directory / f"{key}_gtFine_instanceIds.png"
            if not instance.is_file():
                raise ValueError(f"Missing {instance}")
            if not semantic.is_file() and not (
                split == "val" and (directory / f"{key}_gtFine_labelTrainIds.png").is_file()
            ):
                raise ValueError(f"Missing {semantic}")


def select(name, paths, check):
    choices = [Path(os.environ[name]).expanduser()] if os.environ.get(name) else paths
    valid = set()
    for candidate in choices:
        try:
            check(candidate)
            valid.add(str(candidate.resolve()))
        except (OSError, ValueError) as error:
            print(f"Skipped {candidate}: {error}", file=sys.stderr)
    if len(valid) != 1:
        raise ValueError(f"Set {name} to one directory. Valid candidates: {sorted(valid)}")
    return valid.pop()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=str(ROOT), universal_newlines=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "train", "sweep", "both", "boundary", "depth", "combined", "final"))
    args = parser.parse_args()
    if git("status", "--porcelain"):
        raise ValueError("Submit from a clean checkout. Check git status first.")
    env = os.environ.copy()
    env["SEG_COMMIT"] = git("rev-parse", "HEAD")
    env["SEG_IMAGE"] = os.environ.get("SEG_IMAGE", str(Path.home() / "containers/pytorch_24.03.sqsh"))
    image = Path(env["SEG_IMAGE"])
    if image.is_absolute() and not (image.is_file() and image.stat().st_size and os.access(str(image), os.R_OK)):
        raise ValueError(f"Cannot read {image}. Set SEG_IMAGE to the Pyxis image.")
    checks = {"SEG_DATA": check_data, "SEG_PIDNET": check_source,
              "SEG_WEIGHTS": lambda path: check_weights(path / WEIGHT_NAME)}
    candidates = {} if all(env.get(k) for k in checks) else discover(Path.home())
    errors = []
    for name, check in checks.items():
        try:
            env[name] = select(name, candidates.get(name, []), check)
            print(f"{name}={env[name]}")
        except ValueError as error:
            errors.append(str(error))
    if errors:
        raise ValueError("\n".join(errors) + "\nSee docs/hpc.md for staging instructions.")
    print(f"Commit {env['SEG_COMMIT']}, image {env['SEG_IMAGE']}", flush=True)
    if args.mode == "check":
        print("Input checks passed. No job submitted.")
        return
    for folder in ("logs", "runs"):
        (ROOT.parent / folder).mkdir(exist_ok=True)
    cmd = ["sbatch", "--parsable", "--export=ALL"]
    if args.mode == "final":
        final_checkpoints(ROOT.parent / "runs")
        cmd.append("--job-name=pid-final")
    if args.mode in ("both", "boundary", "depth", "combined"):
        for group in (["boundary", "depth"] if args.mode == "both" else [args.mode]):
            job = subprocess.check_output(
                cmd + ["--job-name=pid-" + group, "scripts/hpc/finetune.slurm", group],
                cwd=str(ROOT), env=env, universal_newlines=True).strip().split(";")[0]
            print(f"Submitted {group} {job}\ntail -n 10 ../logs/pidnet-{job}.log\n"
                  f"cat ../runs/pidnet-s_{job}_{group}/comparison.json", flush=True)
        return
    if args.mode == "smoke":
        cmd.append("--time=00:20:00")
    cmd.extend(["scripts/hpc/finetune.slurm", args.mode])
    job = subprocess.check_output(cmd, cwd=str(ROOT), env=env,
                                  universal_newlines=True).strip().split(";")[0]
    suffix = "paired" if args.mode == "train" else args.mode
    print(f"Submitted {job}\nsqueue -j {job}\ntail -f ../logs/pidnet-{job}.log")
    print(f"cat ../runs/pidnet-s_{job}_{suffix}/comparison.json")
    if args.mode == "final":
        print(f"Check completion with cat ../runs/pidnet-s_{job}_final/complete.json")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
