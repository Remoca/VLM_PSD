"""Greedy target and tree or chain SD with EAGLE-2 or EAGLE-3 on Jetsons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from protocol import send, receive

ROOT = Path(__file__).resolve().parents[1]
EOS = {151643, 151645}


class Cluster:
    def __init__(self, mode, layout="5C", draft_head="checkpoint", pipeline=False, view_count=5, draft_last=False, forward_one=False):
        self.mode = mode
        self.eagle2 = mode in {"eagle2", "eagle2-chain4"}
        if pipeline and not self.eagle2:
            raise ValueError("PLLAMA block streaming requires an EAGLE-2 proposal mode")
        self.pipeline = pipeline
        if draft_last and mode != "eagle2-chain4":
            raise ValueError("Last-board drafting supports EAGLE-2 chains")
        self.draft_last = draft_last
        if forward_one and layout != "4B":
            raise ValueError("The 4/9/9/6 split is available on the four-board B layout")
        self.forward_one = forward_one
        self.draft_rank = 4 if draft_last else 0
        self.layout = layout
        if view_count not in (4,5) or (view_count == 4 and layout not in {"4B","4C"}):
            raise ValueError("Four views require a four-board layout")
        self.view_count = view_count
        self.draft_head = draft_head
        self.ranks = [0,1,2,4] if layout in {"4B","4C"} else list(range(5))
        self.boards = {rank:rank+6 for rank in self.ranks}
        if os.environ.get("VLM_PSD_SPARE_08") == "11":
            self.boards[2] = 11
        self.workers = {}
        self.loaded = {}
        self.rpc_locks = {rank: threading.Lock() for rank in self.ranks}
        self.pool = ThreadPoolExecutor(len(self.ranks))

    def __enter__(self):
        try:
            for rank in self.ranks:
                worker = "camera_worker.py"
                if self.draft_last and rank in (0,4):
                    worker = "tail_draft_worker/camera_worker.py"
                if self.forward_one:
                    worker = "forward_one_worker/camera_worker.py"
                cmd = f"cd ~/VLM_PSD/qwen7b && PYTHONPATH=. HF_HUB_OFFLINE=1 exec ../venv/bin/python -Bu {worker} {rank} --shift"
                if self.draft_last and rank in (0,4):
                    cmd += " --draft-last"
                if self.forward_one:
                    cmd += " --forward-one"
                if self.layout=="4B":
                    cmd += " --four"
                elif self.layout=="4C":
                    cmd += " --four-distributed"
                elif self.layout=="5B":
                    cmd += " --central-only"
                if self.mode != "target":
                    cmd += " --eagle"
                if self.eagle2:
                    cmd += " --eagle2"
                if self.view_count == 4:
                    cmd += " --one-view-per-board"
                self.workers[rank]=subprocess.Popen([sys.executable, "board.py", str(self.boards[rank]), "bash", "-c", cmd],
                                                     cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            for rank, p in self.workers.items():
                row=receive(p.stdout)[0]
                assert row["rank"] == rank
                self.loaded[self.boards[rank]]=row
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        self.pool.shutdown()
        for p in self.workers.values():
            p.stdin.close()
        for p in self.workers.values():
            p.wait()

    def __exit__(self, *exc):
        self.close()

    def call(self, rank, meta, data=b"", timing=None):
        worker = self.workers[rank]
        if self.pipeline and meta["op"] in {"draft_roll","draft_argmax","draft_step","logprobs","draft_expand","draft_local_chain"}:
            timing = self.draft_rpc_times
        if self.draft_head == "target" and meta["op"] in {"logprobs","draft_argmax"}:
            meta = dict(meta, head="target")
        with self.rpc_locks[rank]:
            if timing is not None:
                start = time.perf_counter()
            send(worker.stdin, meta, data)
            result = receive(worker.stdout)
            if timing is not None:
                timing.append((start,time.perf_counter()))
            return result

    def target(self, op, **kwargs):
        meta, raw = {"op": op, **kwargs}, b""
        for rank in self.ranks:
            meta, raw = self.call(rank, meta, raw)
        return meta, raw

    def draft_features(self, path):
        if self.draft_last:
            return self.call(0, {"op":"draft_prompt"})[1] if path is None else b""
        ranks = [4] if self.eagle2 else [2,4]
        return b"".join(self.pool.map(lambda r:self.call(r,{"op":"aux","path":path})[1],ranks))

    def encode_local_views(self, rank):
        count = 2 if self.layout == "4C" and self.view_count == 5 and rank == 2 else 1
        return [self.call(rank, {"op":"encode", "keep":0, "image_index":i}) for i in range(count)]

    def prepare_input(self):
        if self.layout in {"4C","5C"}:
            groups = self.pool.map(self.encode_local_views, self.ranks)
            features = [feature for group in groups for feature in group]
            assert len(features) == self.view_count
            assembled, _ = self.call(0, {"op":"assemble", "mode":"local", "grids":[m["grid"] for m,_ in features],
                                     "indices":[m["indices"] for m,_ in features]}, b"".join(data for _,data in features[1:]))
        else:
            images=list(self.pool.map(lambda r:self.call(r,{"op":"jpeg_group"}),self.ranks[1:]))
            sizes=[n for meta,_ in images for n in meta["sizes"]]
            assert len(sizes) == self.view_count - 1
            assembled,_=self.call(0,{"op":"assemble","mode":"central_serial","sizes":sizes},
                                  b"".join(raw for _,raw in images))
        assert assembled.get("view_count",5) == self.view_count
        return assembled["context"]

    def run(self, limit, *, steps=4, width=6, budget=24):
        if min(steps, width, budget) < 1:
            raise ValueError("Proposal dimensions must be positive")
        self.draft_rpc_times = []
        start = time.perf_counter()
        context = self.prepare_input()
        input_ready = time.perf_counter()
        first, _ = self.target("prefill")
        ids = [first["token"]]
        first_at = time.perf_counter()
        rounds = []
        pipeline_stats = {}
        if self.pipeline:
            from pll_pipeline import decode_pipeline
            pipeline_stats = decode_pipeline(self, ids, context, limit, rounds, self.mode == "eagle2-chain4",
                                             steps=steps, width=width, budget=budget)
        elif self.mode != "target":
            from tree_controller import decode
            decode(self, ids, context, limit, rounds, chain=self.mode in {"chain4", "eagle2-chain4"},
                   lookup=self.mode == "eagle3-lookup", steps=steps, width=width, budget=budget)
        else:
            while len(ids) < limit and ids[-1] not in EOS:
                meta, _ = self.target("decode", token=ids[-1])
                ids.append(meta["token"])
        finish = time.perf_counter()
        peak=dict(zip(self.loaded,self.pool.map(lambda r:self.call(r,{"op":"memory_peak"})[0]["peak_cuda_bytes"],self.ranks)))
        return dict(mode=self.mode, layout=self.layout, draft_head=self.draft_head, draft_board=self.boards[self.draft_rank] if self.mode!="target" else None, loaded=self.loaded, worker_peak_cuda_bytes=peak, context=context, ids=ids, pipeline=self.pipeline, pipeline_stats=pipeline_stats,
                    input_ready_s=input_ready-start, ttft_s=first_at-start, total_s=finish-start, decode_s=finish-first_at,
                    text=self.call(0, {"op":"text","ids":ids})[0]["text"], eos=ids[-1] in EOS, rounds=rounds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["target","eagle2","eagle2-chain4","eagle3","chain4","eagle3-lookup"])
    p.add_argument("--layout", choices=["5C","5B","4B","4C"], default="5C")
    p.add_argument("--draft-head", choices=["checkpoint","target"], default="checkpoint")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--views", type=int, choices=[4,5], default=5)
    p.add_argument("--pipeline", action="store_true", help="stream speculative blocks through target shards with PLLAMA-style epoch rollback")
    p.add_argument("--draft-last", action="store_true")
    p.add_argument("--forward-one", action="store_true", help="Use the 4/9/9/6 layer split for four-board B")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with Cluster(args.mode,args.layout,args.draft_head,args.pipeline,args.views,args.draft_last,args.forward_one) as cluster, args.output.open("w") as out:
        for rep in range(-1, args.repeat):
            result = dict(rep=rep, **cluster.run(12 if rep < 0 else 192))
            out.write(json.dumps(result, ensure_ascii=False)+"\n")
            out.flush()
            print(args.mode, rep, len(result["ids"]), round(result["total_s"], 2), flush=True)
