"""Export ACNet-Legacy HDN0 for the monochrome branch of the MangaJaNai NPU comparison."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


EXPECTED = "0c3af6ee3ef9c786ff6e2036862497ebfef52c8fe3e30582d9d56776134702cf"


def coefficients(source, name):
    match = re.search(r"\bACNetLegacy_HDN0_NHWC_" + name + r"\[\] = \{([^}]+)\}", source)
    if not match:
        raise ValueError(f"Missing HDN0 {name}")
    values = match[1].strip().rstrip(",").replace("f", "")
    return np.fromstring(values, sep=",", dtype="float32")


def convert(source, template_dir, flatc, destination):
    graph = json.loads((template_dir / "quicksrnet-medium-graph.json").read_text())
    types, operators = graph["allTensors"], graph["nodes"]
    tensors, nodes = [], []

    def tensor(example, name, dims=None, data=None):
        item = copy.deepcopy(types[example])
        item["name"] = name
        if dims is not None:
            item["dims"] = list(dims)
        if data is not None:
            item["data"] = list(data.astype("<f2").tobytes())
        tensors.append(item)
        return len(tensors) - 1

    def node(example, name, inputs, output, **properties):
        item = copy.deepcopy(operators[example])
        item.update(name=name, inputIndex=inputs, outputIndex=[output])
        item["primitive"]["value"].update(properties)
        nodes.append(item)

    image = tensor(0, "input", [1, 3, 180, 180])
    perm = tensor(1, "to_nhwc")
    previous = tensor(2, "features_in", [1, 180, 180, 3])
    node(0, "transpose_in", [image, perm], previous)
    source_text = source.read_text()
    kernels = coefficients(source_text, "kernels")
    biases = coefficients(source_text, "biases")
    if kernels.size != 4712 or biases.size != 72:
        raise ValueError("Unexpected upstream legacy convolution dimensions")
    offset = 0
    for i in range(10):
        inputs = 1 if i == 0 else 8
        outputs, width = (4, 1) if i == 9 else (8, 3)
        count = inputs * outputs * width * width
        weights = kernels[offset:offset + count].reshape(outputs, width, width, inputs)
        offset += count
        if i == 0:
            weights = weights * np.array([.299, .587, .114], dtype="float32")
        bias = np.zeros(4, dtype="float32") if i == 9 else biases[8*i:8*i+8]
        w = tensor(3, f"w{i}", weights.shape, weights)
        b = tensor(4, f"b{i}", bias.shape, bias)
        out = tensor(5, f"v{i}", [1, 180, 180, outputs])
        node(1, f"conv{i}", [previous, w, b], out, in_channel=weights.shape[-1],
             out_channel=outputs, kernel_size=[width, width], pad_list=[width//2]*4,
             activation_type="NO_ACTIVATION" if i == 9 else "RELU")
        previous = out

    # Each of four predicted luminances is written at its fixed 2x subpixel position.
    shuffle = np.zeros((4, 2, 2, 3), dtype="float32")
    for phase in range(4):
        shuffle[phase, phase // 2, phase % 2, :] = 1
    w = tensor(26, "shuffle_w", shuffle.shape, shuffle)
    b = tensor(27, "shuffle_b", [3], np.zeros(3))
    nhwc = tensor(28, "shuffled", [1, 360, 360, 3])
    node(-2, "shuffle", [previous, w, b], nhwc, in_channel=4, out_channel=3)
    perm = tensor(24, "to_nchw")
    output = tensor(25, "output", [1, 3, 360, 360])
    node(-1, "transpose_out", [nhwc, perm], output)
    graph.update(nodes=nodes, allTensors=tensors, inputIndex=[image], outputIndex=[output])
    graph["subGraph"][0].update(inputIndices=[image], outputIndices=[output],
                                tensorIndices=list(range(len(tensors))), nodeIndices=list(range(len(nodes))))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "ach0.json"
        model.write_text(json.dumps(graph))
        subprocess.run([flatc, "--no-warnings", "-b", "-o", str(root),
                        str(template_dir / "model.fbs"), str(model)], check=True)
        data = (root / "ach0.ms").read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Generated graph differs from the validated MindIR")
    destination.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coefficients", type=Path)
    parser.add_argument("template_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--flatc", default="flatc")
    args = parser.parse_args()
    convert(args.coefficients, args.template_dir, args.flatc, args.output)
