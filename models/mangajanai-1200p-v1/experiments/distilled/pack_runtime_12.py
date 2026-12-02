"""Repack the retained MangaJaNai 12-RRDB model for a 176x240 tile core."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

import flatbuffers

INPUT_SHA256 = "ec0f70a7d126a36e23a6fb861e90911954a369a9b6854694054aa0859c0d37e4"
OUTPUT_SHA256 = "8f8f1e239e796f88096cbd03bae1aa530aeac644c29228013da6e76a30600950"


def pack(source, output, flatc, schema):
    if source.resolve() == output.resolve():
        raise ValueError("Output must differ from input")
    data = source.read_bytes()
    if sha256(data).hexdigest() != INPUT_SHA256:
        raise ValueError("Expected the distilled 12-RRDB graph from apply_delta.py")
    with tempfile.TemporaryDirectory() as generated:
        subprocess.run([str(flatc), "--no-warnings", "--python", "--gen-object-api", "-o", generated,
                        *(str(schema / name) for name in ("model.fbs", "ops.fbs", "ops_types.fbs"))],
                       check=True)
        sys.path.insert(0, generated)
        try:
            from mindspore.schema.MetaGraph import MetaGraph, MetaGraphT
            model = MetaGraphT.InitFromObj(MetaGraph.GetRootAs(data))
            if len(model.subGraph) != 1 or len(model.nodes) != 579:
                raise ValueError("Unexpected graph topology")
            subgraph = model.subGraph[0]
            used = {int(i) for node in model.nodes for indices in (node.inputIndex, node.outputIndex) for i in indices}
            if used != set(subgraph.tensorIndices):
                raise ValueError("Subgraph and operators reference different tensors")
            order = sorted(used)
            remap = {old: new for new, old in enumerate(order)}

            def reindex(values):
                return [remap[int(v)] for v in values]

            model.inputIndex = reindex(model.inputIndex)
            model.outputIndex = reindex(model.outputIndex)
            subgraph.inputIndices = reindex(subgraph.inputIndices)
            subgraph.outputIndices = reindex(subgraph.outputIndices)
            subgraph.tensorIndices = reindex(subgraph.tensorIndices)
            for node in model.nodes:
                node.inputIndex = reindex(node.inputIndex)
                node.outputIndex = reindex(node.outputIndex)
            model.allTensors = [model.allTensors[i] for i in order]
            for tensor in model.allTensors:
                if tensor.data is not None and len(tensor.data):
                    continue
                dims = list(tensor.dims)
                if len(dims) != 4 or dims[0] != 1:
                    raise ValueError("Unexpected activation shape")
                # Only the graph endpoints use NCHW. Internal activations use NHWC.
                height = 2 if dims[1] == 3 else 1
                side = int(dims[height])
                if side != dims[height+1] or side not in (90, 180, 360):
                    raise ValueError("Unknown activation layout")
                dims[height:height+2] = [side * 260 // 180, side * 196 // 180]
                tensor.dims = dims
            builder = flatbuffers.Builder(len(data))
            builder.Finish(model.Pack(builder), file_identifier=b"MSL2")
            packed = builder.Output()
        finally:
            sys.path.remove(generated)
    if sha256(packed).hexdigest() != OUTPUT_SHA256:
        raise ValueError("Output differs from the graph validated on device")
    output.write_bytes(packed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--flatc", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True, help="MindSpore Lite schema directory")
    args = parser.parse_args()
    pack(args.source, args.output, args.flatc.resolve(), args.schema)
