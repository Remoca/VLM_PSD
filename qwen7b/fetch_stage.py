"""Materialize only this board's tensors from revision-pinned HTTP byte ranges."""
import concurrent.futures as cf
import json
import os
import re
import socket
import struct
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BASE = "https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/resolve/" + REV + "/"
RANGES = [(0, 2), (2, 9), (9, 16), (16, 23), (23, 28)]
FOUR_DEVICE_RANGES = {0:(0,4), 1:(4,13), 2:(13,22), 4:(22,28)}

def owner(name, four_devices=False):
    if name.startswith(("visual.", "model.embed_tokens.")):
        return 0
    if name.startswith(("lm_head.", "model.norm.")):
        return 4
    match = re.match(r"model\.layers\.(\d+)\.", name)
    if not match:
        raise ValueError(name)
    ranges = FOUR_DEVICE_RANGES.items() if four_devices else enumerate(RANGES)
    return next(i for i, (a,b) in ranges if a <= int(match[1]) < b)

def request(name, span=None):
    headers = {}
    url = BASE + name
    if span:
        a,b = span
        headers["Range"] = f"bytes={a}-{b-1}"
        url += f"?chunk={a}-{b-1}"
    for attempt in range(6):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if span and (response.status != 206 or not response.headers.get("Content-Range","").startswith(f"bytes {a}-{b-1}/")):
                    raise RuntimeError("Server did not return requested byte range")
                data = response.read()
                if span and len(data)!=b-a:
                    raise IOError("Short range")
                return data
        except Exception:
            if attempt==5:
                raise
            time.sleep(2**attempt)

def run(rank, vision_only=False, four_devices=False):
    if not four_devices:
        expected_board = 11 if rank == 2 and os.environ.get("VLM_PSD_SPARE_08") == "11" else rank + 6
        assert int(socket.gethostname().rsplit("-",1)[1]) == expected_board
    root=Path("camera_weights" if vision_only else "weights")
    root.mkdir(exist_ok=True)
    for name in ["config.json","model.safetensors.index.json"] + (["merges.txt","vocab.json","preprocessor_config.json","tokenizer_config.json","tokenizer.json","chat_template.json","generation_config.json"] if rank==0 else (["preprocessor_config.json"] if vision_only else [])):
        dest=root/name
        if not dest.exists():
            partial = dest.with_suffix(".partial")
            partial.write_bytes(request(name))
            partial.replace(dest)
    index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    expected={k for k in index if k.startswith("visual.")} if vision_only else {k for k in index if owner(k,four_devices)==rank}
    total=0
    for source in sorted({index[k] for k in expected}):
        output=root/source
        head=request(source,(0,262144))
        size=struct.unpack("<Q",head[:8])[0]
        hdr=json.loads(head[8:8+size])
        subset={k:dict(hdr[k]) for k in sorted(expected,key=lambda k:hdr[k]["data_offsets"][0] if k in hdr else -1) if index[k]==source}
        groups=[]
        cursor=0
        for name,meta in subset.items():
            a,b=meta["data_offsets"]
            if groups and groups[-1][1]==a:
                groups[-1][1]=b
            else:
                groups.append([a,b,cursor])
            meta["data_offsets"]=[cursor,cursor+b-a]
            cursor+=b-a
        header=json.dumps(subset,separators=(",",":")).encode()
        header+=b" "*(-len(header)%8)
        prefix=struct.pack("<Q",len(header))+header
        total+=cursor
        if output.exists() and output.stat().st_size==len(prefix)+cursor:
            with output.open("rb") as existing:
                if existing.read(len(prefix))==prefix:
                    continue
        tmp=output.with_suffix(".partial")
        with tmp.open("w+b") as f:
            f.write(prefix)
            f.flush()
            jobs=[]
            for a,b,offset in groups:
                for p in range(a,b,16*1024**2):
                    jobs.append((size+8+p,size+8+min(b,p+16*1024**2),len(prefix)+offset+p-a))
            def copy(job):
                a,b,dst=job
                data=request(source,(a,b))
                assert os.pwrite(f.fileno(),data,dst)==len(data)
            with cf.ThreadPoolExecutor(4) as pool:
                for _ in pool.map(copy,jobs):
                    pass
            assert f.seek(0,2)==len(prefix)+cursor
        tmp.replace(output)
        print(source,cursor,flush=True)
    ranges = FOUR_DEVICE_RANGES if four_devices else RANGES
    manifest=dict(rank=rank,revision=REV,layers=[] if vision_only else ranges[rank],bytes=total,tensors=sorted(expected))
    if four_devices:
        manifest["layout"] = "4-9-9-6"
    partial=root/"stage.json.partial"
    partial.write_text(json.dumps(manifest,indent=2))
    partial.replace(root/"stage.json")
    print("ready",rank,len(expected),total,flush=True)

if __name__=="__main__":
    run(int(sys.argv[1]), "--vision-only" in sys.argv[2:])
