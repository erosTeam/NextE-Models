"""Export a tested static tile shape from the MangaJaNai V1 1200p MindIR."""
import argparse
from hashlib import sha256
from pathlib import Path
import struct

from flatbuffers.table import Table


BASE = "7be27e89b087f5d8f122dfeefbe815d784daec93f29accfdb956fee103dd133c"
PROFILES = {
    "176x240": (176, 240, "09c5b3dd724e72f8c5b0373511600bbb42a71a62f329691ab7fb29c044c966de"),
    "344x320": (344, 320, "15b2810052b6ffa5838aa1faed519e6e120828a5cf978ad6b33aa9c3bf40d277"),
}


def specialize(model: Path, output: Path, profile: str):
    """Use the same ten-pixel halo on every side as the reference 160x160 core."""
    if model.resolve() == output.resolve():
        raise ValueError("Use a separate output file")
    data = bytearray(model.read_bytes())
    if sha256(data).hexdigest() != BASE:
        raise ValueError("Expected the reference 180x180 MangaJaNai MindIR")
    width, height, digest = PROFILES[profile]
    graph = Table(data, struct.unpack_from("<I", data)[0])
    vector = graph.Offset(4 + 2 * 7)
    start = graph.Vector(vector)
    for index in range(graph.VectorLen(vector)):
        tensor = Table(data, graph.Indirect(start + 4 * index))
        payload = tensor.Offset(4 + 2 * 6)
        if payload and tensor.VectorLen(payload):
            continue
        dims = tensor.Offset(4 + 2 * 2)
        if not dims or tensor.VectorLen(dims) != 4:
            raise ValueError(f"Unexpected rank at tensor {index}")
        offset = tensor.Vector(dims)
        shape = struct.unpack_from("<4i", data, offset)
        # The RGB graph endpoints are NCHW. Intermediate activations are NHWC.
        axis = 2 if shape[1] == 3 else 1
        side = shape[axis]
        if shape[0] != 1 or side != shape[axis + 1] or side not in (90, 180, 360):
            raise ValueError(f"Unexpected activation layout at tensor {index}: {shape}")
        struct.pack_into("<2i", data, offset + 4 * axis, side * (height + 20) // 180,
                         side * (width + 20) // 180)
    if sha256(data).hexdigest() != digest:
        raise ValueError("Export differs from the device-tested graph layout")
    output.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    specialize(args.model, args.output, args.profile)
