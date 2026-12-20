"""Image build step: download nomic-embed-text v1.5 (pinned revision and checksums) into the current folder.

The weights are moved into a file of their own, which ONNX Runtime can map and share between processes.
"""

import hashlib
import urllib.request

import onnx

BASE = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/resolve/e9b6763023c676ca8431644204f50c2b100d9aab"
FILES = {
    "onnx/model.onnx": ("/tmp/model.onnx", "147d5aa88c2101237358e17796cf3a227cead1ec304ec34b465bb08e9d952965"),
    "tokenizer.json": ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
}

for name, (destination, expected) in FILES.items():
    urllib.request.urlretrieve(f"{BASE}/{name}", destination)
    with open(destination, "rb") as downloaded:
        actual = hashlib.file_digest(downloaded, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"{name}: checksum {actual}, expected {expected}")

onnx.save_model(
    onnx.load("/tmp/model.onnx"),
    "model.onnx",
    save_as_external_data=True,
    all_tensors_to_one_file=True,
    location="model.onnx_data",
    size_threshold=1024,
)
