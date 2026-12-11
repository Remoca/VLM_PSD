"""Copy one pinned decoder layer without loading it into CPU or GPU memory."""
import json
import os
from pathlib import Path
import struct
import sys

from fetch_stage import REV, RANGES

SHIFTED_RANGES = [(0, 3), (3, 10), (10, 17), (17, 24), (24, 28)]
# Keys retain the five-board rank (board number minus six).
FOUR_RANGES = {0:(0,3), 1:(3,12), 2:(12,21), 4:(21,28)}


def extra_layers(rank):
    start, end = FOUR_RANGES[rank]
    old_start, old_end = RANGES[rank]
    # The previous five-board shift already placed old_end on ranks 0..2.
    return [i for i in range(start, end) if not old_start <= i < old_end + (rank < 4)]


def read_header(file):
    length = struct.unpack("<Q", file.read(8))[0]
    return json.loads(file.read(length)), length + 8


def stream_layer(layer):
    manifest = json.loads(Path("weights/stage.json").read_text())
    src_start, src_end = RANGES[manifest["rank"]]
    assert manifest["revision"] == REV and src_start <= layer < src_end
    prefix = f"model.layers.{layer}."
    entries = {}
    parts = []
    cursor = 0
    for path in sorted(Path("weights").glob("*.safetensors")):
        with path.open("rb") as file:
            header, start = read_header(file)
            for name, record in sorted(header.items()):
                if not name.startswith(prefix):
                    continue
                begin, end = record["data_offsets"]
                length = end - begin
                entries[name] = dict(record, data_offsets=[cursor, cursor+length])
                parts.append((path, start+begin, length))
                cursor += length
    assert set(entries) == {k for k in manifest["tensors"] if k.startswith(prefix)} and cursor > 0
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    out = sys.stdout.buffer
    out.write(struct.pack("<Q", len(header)))
    out.write(header)
    for path, offset, length in parts:
        with path.open("rb") as file:
            file.seek(offset)
            while length:
                data = file.read(min(length, 1024**2))
                if not data:
                    raise EOFError(path)
                out.write(data)
                length -= len(data)


def store_layer(layer, four=False, forward_one=False):
    manifest = json.loads(Path("weights/stage.json").read_text())
    rank = manifest["rank"]
    assert manifest["revision"] == REV
    if forward_one:
        assert rank in (0,1,2) and layer == FOUR_RANGES[rank][1]
        folder = Path("forward_one_weights")
    else:
        assert (layer in extra_layers(rank)) if four else (RANGES[rank][1] == layer)
        folder = Path("four_weights" if four else "shifted_weights")
    folder.mkdir(exist_ok=True)
    final = folder / f"layer-{layer}.safetensors"
    partial = final.with_suffix(f".{os.getpid()}.partial")
    try:
        with partial.open("w+b") as file:
            while chunk := sys.stdin.buffer.read(1024**2):
                file.write(chunk)
            size = file.tell()
            file.seek(0)
            header, start = read_header(file)
            prefix = f"model.layers.{layer}."
            index = json.loads(Path("weights/model.safetensors.index.json").read_text())["weight_map"]
            assert set(header) == {name for name in index if name.startswith(prefix)}
            assert size == start + max(entry["data_offsets"][1] for entry in header.values())
        partial.replace(final)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.argv[1] == "store-forward":
        store_layer(int(sys.argv[2]), forward_one=True)
    elif sys.argv[1] == "store-four":
        store_layer(int(sys.argv[2]), four=True)
    else:
        {"send": stream_layer, "store": store_layer}[sys.argv[1]](int(sys.argv[2]))
