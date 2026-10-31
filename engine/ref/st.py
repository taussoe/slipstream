"""Raw safetensors reader for the numpy reference: returns bytes reinterpreted as plain numpy
dtypes (BF16 -> uint16, F8_E4M3 -> uint8), because numpy has no bf16/fp8 types."""
import glob
import json
import struct

import numpy as np

_NP = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "U8": np.uint8,
       "I8": np.int8, "I32": np.int32, "U32": np.uint32, "I64": np.int64, "U16": np.uint16, "I16": np.int16}


class Checkpoint:
    def __init__(self, snapshot: str):
        self.index = {}
        for f in sorted(glob.glob(f"{snapshot}/*.safetensors")):
            with open(f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                hdr = json.loads(h.read(n))
            for name, t in hdr.items():
                if name == "__metadata__":
                    continue
                b, e = t["data_offsets"]
                self.index[name] = (f, 8 + n + b, e - b, t["dtype"], tuple(t["shape"]))

    def overlay(self, path: str) -> int:
        """tensors of one more safetensors file replace the snapshot's of the same name, shape and dtype (e.g. a
        fine-tuned drafter's merged weights); returns how many"""
        with open(path, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            hdr = json.loads(h.read(n))
        k = 0
        for name, t in hdr.items():
            if name == "__metadata__":
                continue
            assert name in self.index, f"overlay {name}: not in the checkpoint"
            old = self.index[name]
            assert (old[3], old[4]) == (t["dtype"], tuple(t["shape"])), (name, old[3:], t["dtype"], t["shape"])
            b, e = t["data_offsets"]
            self.index[name] = (path, 8 + n + b, e - b, t["dtype"], tuple(t["shape"]))
            k += 1
        return k

    def __contains__(self, name):
        return name in self.index

    def get(self, name: str) -> np.ndarray:
        f, off, nbytes, dt, shape = self.index[name]
        with open(f, "rb") as h:
            h.seek(off)
            buf = h.read(nbytes)
        return np.frombuffer(buf, dtype=_NP[dt]).reshape(shape)

    def rows(self, name: str, idx) -> np.ndarray:
        """Read selected rows (first axis) of a tensor without loading the rest: one seek+read per row."""
        f, off, nbytes, dt, shape = self.index[name]
        rowbytes = nbytes // shape[0]
        out = bytearray()
        with open(f, "rb") as h:
            for r in idx:
                h.seek(off + int(r) * rowbytes)
                out += h.read(rowbytes)
        return np.frombuffer(bytes(out), dtype=_NP[dt]).reshape((len(idx),) + shape[1:])
