"""Run the four-view model on a sample or four local JPEGs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", metavar="JPEG",
                        help="Four JPEG paths in device role order (1 through 4)")
    parser.add_argument("--runtime", type=Path, default=os.environ.get("VLM_PSD_HOME"),
                        help="Controller runtime directory (or set VLM_PSD_HOME)")
    parser.add_argument("--hosts", nargs=4, metavar=("FIRST", "SECOND", "THIRD", "LAST"),
                        help="Four SSH destinations in role order; omit to use the runtime's managed inventory")
    parser.add_argument("--worker-dir", default=os.environ.get("WORKER_DIR"),
                        help="Installation folder under each worker's home (default: vlm-four-view)")
    args = parser.parse_args()
    if len(args.images) not in (0, 4):
        parser.error("Supply four JPEG paths, or omit them to use the sample.")
    if args.hosts and (len(set(args.hosts)) != 4 or any(h.startswith("-") or not h.strip() for h in args.hosts)):
        parser.error("Supply four distinct SSH destinations.")
    if args.worker_dir and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",args.worker_dir):
        parser.error("--worker-dir must be one directory name under the worker's home")
    runtime = args.runtime
    if runtime is None:
        locations = [Path(__file__).resolve().parents[1], Path.cwd(), Path.home() / "Desktop/VLM_PSD"]
        runtime = next((p for p in locations if (p / "qwen7b/compare_sd.py").is_file()), locations[0])
    runtime = runtime.expanduser().resolve()
    if not (runtime / "qwen7b/compare_sd.py").is_file():
        parser.error(f"Controller runtime missing in {runtime}. Use --runtime PATH.")
    sys.path.insert(0, str(runtime / "qwen7b"))
    from compare_sd import Cluster
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen7b"))
    from camera_inputs import select_views
    from protocol import receive

    class SSHCluster(Cluster):
        """Start the fixed four-board deployment using the operator's SSH configuration."""
        def __enter__(self):
            self.boards = dict(zip(self.ranks, args.hosts))
            try:
                for rank, host in self.boards.items():
                    directory = args.worker_dir or "vlm-four-view"
                    location = f"cd ~/{directory}/qwen7b"
                    if not args.worker_dir:
                        location = "if test -d ~/vlm-four-view; then cd ~/vlm-four-view/qwen7b; else cd ~/VLM_PSD/qwen7b; fi"
                    command = ("set -eu; " + location + "; worker=camera_worker.py; "
                               "if test -f forward_one_worker/camera_worker.py; then worker=forward_one_worker/camera_worker.py; fi; "
                               "exec env PYTHONPATH=. HF_HUB_OFFLINE=1 "
                               f'../venv/bin/python -Bu "$worker" {rank} '
                               "--shift --four --forward-one --eagle --eagle2 --one-view-per-board")
                    if rank in (self.ranks[0], self.ranks[-1]):
                        command += " --draft-last"
                    self.workers[rank] = subprocess.Popen(
                        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "--", host, command],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                for rank, worker in self.workers.items():
                    meta, _ = receive(worker.stdout)
                    bounds = {0:[0,4], 1:[4,13], 2:[13,22], 4:[22,28]}
                    if meta.get("rank") != rank or meta.get("layers") != bounds[rank]:
                        raise RuntimeError(f"Unexpected role or model layers on {self.boards[rank]}")
                    self.loaded[self.boards[rank]] = meta
            except BaseException:
                self.close()
                raise
            return self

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
        if (samples / "inputs.json").is_file():
            group = json.loads((samples / "inputs.json").read_text())["groups"]["G1"]
            folder = samples / "images"
        else:
            examples = Path(__file__).resolve().parents[1] / "examples"
            sys.path.insert(0, str(examples))
            from sample_views import get_sample
            group, folder = get_sample(examples)
    cluster_type = SSHCluster if args.hosts else Cluster
    if not args.hosts:
        if not (runtime / "board.py").is_file():
            parser.error("Use --hosts FIRST SECOND THIRD LAST to identify the four workers.")
        os.environ.setdefault("VLM_PSD_SPARE_08", "11")
    with cluster_type("eagle2-chain4", "4B", pipeline=True, view_count=4,
                 draft_last=True, forward_one=True) as cluster:
        select_views(cluster, group, folder)
        result = cluster.run(512, steps=2)
    print(result["text"])
    print(f"Response time: {result['total_s']:.2f} s")


if __name__ == "__main__":
    main()
