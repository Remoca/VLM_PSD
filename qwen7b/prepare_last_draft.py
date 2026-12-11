"""Export nano06's EAGLE-2 draft and input embedding for use on nano10."""
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile

import torch
from safetensors import safe_open


def export(source, destination):
    destination.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with safe_open(source/"model.safetensors", framework="pt") as weights:
        header = {}
        offset = 0
        # The target output head stays on nano10. Only the draft and input
        # embeddings need a copy, in the same FP16 dtype as the original run.
        for key in sorted(set(weights.keys()) - {"weight"}):
            shape = weights.get_slice(key).get_shape()
            size = 2 * math.prod(shape)
            header[key] = dict(dtype="F16",shape=shape,data_offsets=[offset,offset+size])
            offset += size
        data = json.dumps(header,separators=(",",":")).encode()
        data += b" " * (-len(data) % 8)
        with tempfile.NamedTemporaryFile(dir=destination,delete=False) as out:
            partial = Path(out.name)
            try:
                out.write(struct.pack("<Q",len(data)))
                out.write(data)
                for key, entry in header.items():
                    tensor = weights.get_slice(key)
                    for row in range(0,entry["shape"][0],512):
                        out.write(tensor[row:row+512].half().contiguous().numpy().tobytes())
                out.close()
                partial.replace(destination/"model.safetensors")
            finally:
                partial.unlink(missing_ok=True)
    shutil.copyfile(source/"config.json",destination/"config.json")


if __name__ == "__main__":
    export(Path("eagle2"),Path("eagle2_local"))
