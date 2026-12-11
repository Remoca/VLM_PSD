"""Length-prefixed FP16 activation payloads with a JSON metadata line."""
import json

def send(stream, meta, data=b""):
    stream.write(json.dumps(dict(meta, nbytes=len(data)),separators=(",",":")).encode()+b"\n")
    stream.write(data)
    stream.flush()

def receive(stream):
    line=stream.readline()
    if not line:
        raise EOFError("Stage closed connection")
    meta=json.loads(line)
    size=meta.pop("nbytes")
    if not 0<=size<=128*1024**2:
        raise ValueError("Unexpected activation length")
    data=stream.read(size)
    if len(data)!=size:
        raise EOFError("Incomplete activation")
    return meta,data
