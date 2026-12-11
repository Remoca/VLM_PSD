"""Run the lab's four-view model on the sample images or four local JPEGs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", metavar="JPEG",
                        help="Four JPEG paths in board order: 06, 07, 11, 10")
    parser.add_argument("--runtime", type=Path, default=Path.home() / "Desktop/VLM_PSD",
                        help="Mac runtime directory (default: ~/Desktop/VLM_PSD)")
    args = parser.parse_args()
    if len(args.images) not in (0, 4):
        parser.error("Supply four JPEG paths, or omit them to use the sample.")
    runtime = args.runtime.expanduser().resolve()
    if not (runtime / "qwen7b/compare_sd.py").is_file():
        parser.error(f"Lab runtime missing in {runtime}. Use --runtime PATH.")
    os.environ["VLM_PSD_SPARE_08"] = "11"
    sys.path.insert(0, str(runtime / "qwen7b"))
    from compare_sd import Cluster
    from multigroup_sweep import select_views

    if args.images:
        folder = Path.cwd()
        group = []
        for path in args.images:
            path = path.expanduser().resolve()
            if not path.is_file():
                parser.error(f"Image missing: {path}")
            data = path.read_bytes()
            if not data.startswith(b"\xff\xd8\xff"):
                parser.error(f"Expected a JPEG image: {path}")
            group.append({"name": str(path), "sha256": hashlib.sha256(data).hexdigest()})
    else:
        samples = runtime / "results/4b-four-views"
        group = json.loads((samples / "inputs.json").read_text())["groups"]["G1"]
        folder = samples / "images"
    with Cluster("eagle2-chain4", "4B", pipeline=True, view_count=4,
                 draft_last=True, forward_one=True) as cluster:
        select_views(cluster, group, folder)
        result = cluster.run(512, steps=2)
    print(result["text"])
    print(f"Response time: {result['total_s']:.2f} s")


if __name__ == "__main__":
    main()
