"""Convert the official MangaJaNai V1 2× 1200p weights to the tested Kirin MindIR graph."""
import argparse
import hashlib
from pathlib import Path
import re
import struct

from flatbuffers.table import Table
import numpy as np
import torch

CHECKPOINT_SHA = "43b784f674bdbf89886a62a64cd5f8d8df92caf4d861bdf4d47dad249ede0267"
TEMPLATE_SHA = "b6ee78c1e01d79fa5fb4ccb0b1bca039f804eb9c8f77e6c37b065869eb25866a"
OUTPUT_SHA = "7be27e89b087f5d8f122dfeefbe815d784daec93f29accfdb956fee103dd133c"
NAMED = {
    "model.0": "conv_first",
    "model.1.sub.23": "conv_body",
    "model.3": "conv_up1",
    "model.6": "conv_up2",
    "model.8": "conv_hr",
    "model.10": "conv_last",
}


def check_digest(data, expected, name):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name} SHA-256 mismatch: {actual}")


def graph_name(key):
    prefix, field = key.rsplit(".", 1)
    if prefix in NAMED:
        return f"{NAMED[prefix]}.{field}"
    block = re.fullmatch(r"model\.1\.sub\.(\d+)\.RDB([123])\.conv([1-5])\.0", prefix)
    if not block or field not in {"weight", "bias"}:
        raise ValueError(f"Unknown checkpoint tensor: {key}")
    index, dense, conv = block.groups()
    return f"body.{index}.rdb{dense}.conv{conv}.{field}"


def kernel_layout(name, value):
    if name == "conv_first.weight":
        # Fold PyTorch 2x pixel-unshuffle into a stride-two 6x6 RGB convolution.
        value = value.reshape(64, 3, 2, 2, 3, 3).transpose(0, 1, 4, 2, 5, 3).reshape(64, 3, 6, 6)
    if value.ndim == 4:
        value = value.transpose(0, 2, 3, 1)
    return np.ascontiguousarray(value, dtype="<f2")


def convert(checkpoint: Path, template: Path, output: Path):
    check_digest(checkpoint.read_bytes(), CHECKPOINT_SHA, checkpoint.name)
    data = bytearray(template.read_bytes())
    check_digest(data, TEMPLATE_SHA, template.name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tensors = {graph_name(k): v.float().numpy() for k, v in state.items()}
    if len(tensors) != 702:
        raise ValueError("Expected all 702 RRDB weights and biases")
    # MindSpore Lite schema slots: MetaGraph.allTensors=7; Tensor.dims=2, data=6, name=9.
    graph = Table(data, struct.unpack_from("<I", data)[0])
    vector = graph.Offset(4 + 2 * 7)
    start = graph.Vector(vector)
    for index in range(graph.VectorLen(vector)):
        tensor = Table(data, graph.Indirect(start + 4 * index))
        name_field = tensor.Offset(4 + 2 * 9)
        name = tensor.String(tensor.Pos + name_field).decode() if name_field else ""
        if name not in tensors:
            continue
        value = kernel_layout(name, tensors.pop(name))
        dims = tensor.Offset(4 + 2 * 2)
        shape = struct.unpack_from(f"<{tensor.VectorLen(dims)}i", data, tensor.Vector(dims))
        payload = tensor.Offset(4 + 2 * 6)
        if shape != value.shape or tensor.VectorLen(payload) != value.nbytes:
            raise ValueError(f"Invalid storage layout for {name}")
        pos = tensor.Vector(payload)
        data[pos:pos + value.nbytes] = value.tobytes()
    if tensors:
        raise ValueError(f"Unmapped checkpoint tensors: {sorted(tensors)}")
    check_digest(data, OUTPUT_SHA, "converted MindIR")
    output.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "template", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    convert(args.checkpoint, args.template, args.output)
