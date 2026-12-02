"""Apply one of the local MangaJaNai graph variants to the verified original MindIR."""
import argparse
from hashlib import sha256
from pathlib import Path
import struct

BASE = "7be27e89b087f5d8f122dfeefbe815d784daec93f29accfdb956fee103dd133c"
BLOCK_SETS = (17, 12, 8)


def apply(base, bundle, block_count, expected):
    if sha256(base).hexdigest() != BASE:
        raise ValueError("Input is not the reference MangaJaNai V1 1200p graph")
    offset = 0
    for blocks in BLOCK_SETS:
        size = struct.unpack_from("<I", bundle, offset)[0]
        offset += 4
        next_offset = offset + size
        if next_offset > len(bundle):
            raise ValueError("Truncated graph delta")
        if blocks == block_count:
            output = bytearray(base)
            count = struct.unpack_from("<I", bundle, offset)[0]
            offset += 4
            for _ in range(count):
                start, length = struct.unpack_from("<II", bundle, offset)
                offset += 8
                if offset + length > next_offset or start + length > len(base):
                    raise ValueError("Patch outside its source or target")
                output[start:start + length] = bundle[offset:offset + length]
                offset += length
            if offset != next_offset or sha256(output).hexdigest() != expected:
                raise ValueError("Reconstructed graph digest mismatch")
            return output
        offset = next_offset
    raise ValueError("Unknown model variant")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("deltas", type=Path)
    parser.add_argument("blocks", type=int, choices=BLOCK_SETS)
    parser.add_argument("expected_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.model.resolve() == args.output.resolve():
        parser.error("The output must differ from the original model")
    args.output.write_bytes(apply(args.model.read_bytes(), args.deltas.read_bytes(), args.blocks, args.expected_sha256))
