"""Build the reader graphs from verified source weights and graph layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_runtime_release_assets import fetch_asset


def verified_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return data


def rewrite_graph_metadata(graph, edits):
    for offset, hex_bytes in edits:
        block = bytes.fromhex(hex_bytes)
        if not 0 <= offset <= len(graph) - len(block):
            raise ValueError("Graph edit extends outside its template")
        graph[offset:offset + len(block)] = block


def build_rgb(spec, cache, output):
    name = spec["name"]
    template = spec["template"]
    graph = bytearray(fetch_asset(template, template, cache).read_bytes())
    artifacts = spec["artifacts"]
    for extension in ("param", "bin"):
        lock = artifacts[extension]
        asset = dict(lock, url=lock["upstream"], fileName=f"{name}.{extension}")
        path = fetch_asset(asset, asset, output)
        if extension == "bin":
            source = path.read_bytes()
    # Each row binds one convolution or bias in the pinned ncnn weights to the
    # matching tensor in the MindIR template. Deconvolution layouts may flip XY.
    for destination, offset, dtype, shape, layout in spec["tensors"]:
        value = np.frombuffer(source, dtype=dtype, offset=offset, count=int(np.prod(shape))).reshape(shape)
        if layout != "b":
            order, swap, flip, *dense = layout
            if order == "io":
                value = value.reshape(shape[1], shape[0], *shape[2:])
            if swap:
                value = value.swapaxes(0, 1)
            if flip:
                value = value[:, :, ::-1, ::-1]
            value = value[:, :, 0, 0] if dense else value.transpose(0, 2, 3, 1)
        data = np.ascontiguousarray(value, dtype="<f2").tobytes()
        graph[destination:destination + len(data)] = data
    rewrite_graph_metadata(graph, spec["graphEdits"])
    path = output / f"{name}.ms"
    path.write_bytes(graph)
    verified_bytes(path, artifacts["ms"]["sha256"])


def build_manga(cache, output, flatc):
    recipe = json.loads((HERE / "manga-source.json").read_text())
    archive = {"fileName": "MangaJaNai_V1_ModelsOnly.zip", "url": recipe["upstream"],
               "bytes": recipe["archiveBytes"], "sha256": recipe["archiveSha256"]}
    with ZipFile(fetch_asset(archive, archive, cache)) as source:
        checkpoint = cache / "2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth"
        checkpoint.write_bytes(source.read(checkpoint.name))
    model_dir = ROOT / "models/mangajanai-1200p-v1"
    teacher = cache / "mangajanai-teacher.ms"
    subprocess.run([sys.executable, str(model_dir / "export.py"), str(checkpoint),
                    str(output / "realesrgan-x2plus-180-fp16.ms"), str(teacher)], check=True)
    build_student(teacher, cache, output, recipe, 12, flatc, model_dir)
    build_student(teacher, cache, output, json.loads((HERE / "manga-8-source.json").read_text()), 8, flatc, model_dir)


def build_student(teacher, cache, output, recipe, blocks, flatc, model_dir):
    graph = bytearray(teacher.read_bytes())
    adapter = HERE / f"student-{blocks}-adapter.npz"
    verified_bytes(adapter, recipe["adapterSha256"])
    with np.load(adapter, allow_pickle=False) as parameters:
        for destination, name in recipe["tensors"]:
            data = parameters[name].tobytes()
            graph[destination:destination + len(data)] = data
    rewrite_graph_metadata(graph, recipe["graphEdits"])
    target = output / recipe["artifact"]["fileName"]
    if blocks == 8:
        # Preserve the exact 176x240 graph validated on both devices.
        target.write_bytes(graph)
        verified_bytes(target, recipe["artifact"]["sha256"])
        return
    student = cache / "mangajanai-student.ms"
    student.write_bytes(graph)
    subprocess.run([sys.executable, str(model_dir / "experiments/distilled/pack_runtime_12.py"),
                    str(student), str(target), "--flatc", str(flatc), "--schema",
                    str(ROOT / "models/quicksrnet-medium-2x")], check=True)
    verified_bytes(target, recipe["artifact"]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flatc", type=Path, required=True)
    args = parser.parse_args()
    for model in json.loads((HERE / "sources.json").read_text()):
        build_rgb(model, args.cache, args.output)
    build_manga(args.cache, args.output, args.flatc)
