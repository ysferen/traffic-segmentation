"""Shared PIDNet-S input checks. Only Python's standard library is needed."""
import hashlib
import json

PIDNET_REV = "4c158cf24ce432f0a8cb43364fae38d93cee0dc3"
SOURCE_HASHES = {
    "__init__.py": "8c7ba055a80b43b6034df3a8e6d9605aff45d7f29bb2c649404b8b600a26feae",
    "pidnet.py": "1692ebc05ea4cc7096abd0b9a2e7e79543d878955af1a9d3d60e7973d6eb623d",
    "model_utils.py": "8817f6367b4c9d094b35cd606926f2937cef98469fff888e3773c1c95ca969aa",
}
CHECKPOINT_HASH = "b51aa935bdb64a0779d776f38267fd49f7cce59413910abbbf0a74934b3d7c01"


WEIGHT_NAME = "PIDNet_S_Cityscapes_val.pt"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(repo):
    for name, expected in SOURCE_HASHES.items():
        path = repo / "models" / name
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"{path} differs from the pinned PIDNet source")


def check_weights(checkpoint):
    if digest(checkpoint) != CHECKPOINT_HASH:
        raise ValueError(f"Expected the original {WEIGHT_NAME} at {checkpoint}")


def final_checkpoints(runs):
    """Verify the fixed epoch-10 selection against the original development runs."""
    depth = runs / "pidnet-s_37693_depth"
    combined = runs / "pidnet-s_37695_combined"
    selected = {"w1": (depth, "full"), "w4": (combined, "full_w4_ring1"),
                "w8": (combined, "full_w8_ring1"), "w8_ring8": (combined, "full_w8_ring8")}
    verified = {}
    for name, (folder, arm) in selected.items():
        path = folder / f"{arm}_epoch10.pt"
        meta = json.loads((path.with_suffix("") / "summary.json").read_text())["provenance"]
        sha = digest(path)
        if (meta["checkpoint_sha256"] != sha or meta["treatment"] != arm
                or meta["epoch"] != 10 or meta["smoke"] or meta["split"] != "dev"
                or meta["input_sha256"] != CHECKPOINT_HASH):
            raise ValueError(f"Unexpected training artifact for {path}")
        verified[name] = (path, sha)
    return verified
