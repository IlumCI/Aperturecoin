# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The .apm container: one canonical file per protocol model.

Layout:
    b"APMODEL1"                      magic
    u32 LE header length
    header                           canonical JSON (sorted keys, no spaces)
    zero padding to a 64-byte boundary
    tensor data, each tensor 64-byte aligned, in header order

The header holds the architecture config, the tokenizer hash and the tensor
table [name, dtype, shape, offset, nbytes]. weights_root is BLAKE3 of the
whole file; model_id is BLAKE3("ApertureModel/v0" || weights_root).
"""

import json
import os
import shutil
import struct
import tempfile

import numpy as np

try:
    from blake3 import blake3 as _blake3
except ImportError:  # pragma: no cover
    _blake3 = None

MAGIC = b"APMODEL1"
ALIGN = 64
DTYPES = {"int8": np.int8, "int32": np.int32, "int64": np.int64}


def blake3_hex(data):
    return _blake3(data).hexdigest()


def blake3_bytes(*parts):
    """BLAKE3 of the concatenation of the parts."""
    if _blake3 is None:  # pragma: no cover
        raise ImportError("the blake3 package is required")
    h = _blake3()
    for p in parts:
        h.update(p)
    return h.digest()


def blake3_file(path):
    h = _blake3()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _pad(n):
    return (-n) % ALIGN


def write(path, config, tensors):
    """tensors: list of (name, np.ndarray) with dtypes in DTYPES."""
    table = []
    offset = 0
    for name, arr in tensors:
        dt = str(arr.dtype)
        assert dt in DTYPES, (name, dt)
        table.append([name, dt, list(arr.shape), offset, arr.nbytes])
        offset += arr.nbytes + _pad(arr.nbytes)
    header = _canonical({"config": config, "tensors": table})
    prefix = MAGIC + struct.pack("<I", len(header)) + header
    with open(path, "wb") as f:
        f.write(prefix + b"\0" * _pad(len(prefix)))
        for _, arr in tensors:
            data = np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
            f.write(data + b"\0" * _pad(len(data)))
    root = blake3_file(path)
    return root, model_id(root)


def model_id(weights_root_hex):
    return blake3_hex(b"ApertureModel/v0" + bytes.fromhex(weights_root_hex))


class StreamWriter:
    """An .apm written tensor by tensor: one tensor in memory at a time.

    The header needs every tensor's metadata before the first byte of data, so
    the data goes to a temporary file and is copied behind the header at the
    end. The file is exactly what write() produces for the same tensors in the
    same order - it exists because a 3B model's int8 weights do not fit in a
    small machine's memory all at once.
    """

    def __init__(self, path):
        self.path = path
        self.table = []
        self.offset = 0
        # Beside the output, not in /tmp: /tmp is a tmpfs on many machines,
        # so the model's data would be held in RAM rather than on disk.
        self.data = tempfile.TemporaryFile(dir=os.path.dirname(os.path.abspath(path)) or ".")

    def add(self, name, arr):
        arr = np.ascontiguousarray(arr)
        dt = str(arr.dtype)
        assert dt in DTYPES, (name, dt)
        self.table.append([name, dt, list(arr.shape), self.offset, arr.nbytes])
        self.offset += arr.nbytes + _pad(arr.nbytes)
        self.data.write(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
        self.data.write(b"\0" * _pad(arr.nbytes))

    def close(self, config):
        header = _canonical({"config": config, "tensors": self.table})
        prefix = MAGIC + struct.pack("<I", len(header)) + header
        with open(self.path, "wb") as f:
            f.write(prefix + b"\0" * _pad(len(prefix)))
            self.data.seek(0)
            shutil.copyfileobj(self.data, f)
        self.data.close()
        root = blake3_file(self.path)
        return root, model_id(root)


def read(path):
    """Return (config, {name: array}) using a read-only memory map."""
    with open(path, "rb") as f:
        head = f.read(12)
        assert head[:8] == MAGIC, "not an .apm file"
        (hlen,) = struct.unpack("<I", head[8:])
        header = json.loads(f.read(hlen))
    base = 12 + hlen + _pad(12 + hlen)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    arrays = {}
    for name, dt, shape, off, nbytes in header["tensors"]:
        raw = mm[base + off: base + off + nbytes]
        arrays[name] = raw.view(np.dtype(DTYPES[dt]).newbyteorder("<")).reshape(shape)
    return header["config"], arrays
