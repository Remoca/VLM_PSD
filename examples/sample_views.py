"""Download the four COCO sample JPEGs and verify them against the replay manifest."""
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen


def get_sample(directory):
    group = json.loads((directory / "sample.json").read_text())
    folder = directory / "images"
    folder.mkdir(exist_ok=True)
    for image in group:
        dest = folder / image["name"]
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == image["sha256"]:
            continue
        with urlopen(image["url"], timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != image["sha256"]:
            raise ValueError(f"Sample checksum mismatch: {dest.name}")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(data)
        Path(f.name).replace(dest)
    return group, folder
