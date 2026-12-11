"""Materialize a single four-device role from pinned public checkpoints."""
import argparse
import hashlib
from pathlib import Path

from fetch_stage import FOUR_DEVICE_RANGES, run

DRAFT_REPO = "Cloudriver/EAGLE-Qwen2.5-VL-7B-Instruct"
DRAFT_REV = "0efa64d433be6eef45f6f58d253b7657fd52ae8d"
DRAFT_SHA256 = "92e389ade57f58148d0e1dec267f5e1dad1a3832183c98cb0b20837f7e457d39"
FP16_SHA256 = "d3c9352fe0257fd515733b1fb20250f2c267d2222033c4eafc0ebce738da1b02"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def prepare_draft():
    from huggingface_hub import hf_hub_download
    from prepare_last_draft import export

    dest = Path("eagle2_local")
    output = dest / "model.safetensors"
    if (dest / "config.json").is_file() and output.is_file() and digest(output) == FP16_SHA256:
        return
    config = Path(hf_hub_download(DRAFT_REPO, "config.json", revision=DRAFT_REV))
    weights = Path(hf_hub_download(DRAFT_REPO, "model.safetensors", revision=DRAFT_REV))
    if digest(weights) != DRAFT_SHA256:
        raise ValueError("The downloaded EAGLE checkpoint failed its SHA-256 check")
    export(weights.parent, dest)
    if config.read_bytes() != (dest / "config.json").read_bytes() or digest(output) != FP16_SHA256:
        raise ValueError("The converted FP16 draft does not match the tested checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", type=int, choices=range(1,5))
    role = parser.parse_args().role
    rank = list(FOUR_DEVICE_RANGES)[role-1]
    run(rank, four_devices=True)
    if role == 4:
        prepare_draft()
    print(f"Role {role} ready", flush=True)
