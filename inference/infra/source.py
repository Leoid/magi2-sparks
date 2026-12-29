# Added for the 4-Spark port (not part of the SandAI release).
"""Where the checkpoint bytes come from: a local directory, or the head Spark's weight server (``tcp://host:port``),
so a Spark without room for its own copy reads its share over the cluster link straight into memory.

Protocol (one request at a time per connection): 4-byte little-endian length + JSON request; reply 8-byte length +
bytes. Requests: {"op": "list"} -> JSON {name: size}; {"op": "read", "file": name, "off": o, "len": n} -> the bytes.
The server only serves regular files directly inside its one directory, read-only.
"""

from __future__ import annotations

import json
import os
import socket
import struct

import torch

_DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "U8": torch.uint8,
    "I64": torch.int64,
    "I32": torch.int32,
    "F8_E4M3": torch.float8_e4m3fn,
}
_ITEM = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I64": 8, "I32": 4, "F8_E4M3": 1}


class LocalSource:
    def __init__(self, directory: str) -> None:
        self.dir = directory
        self._fds: dict[str, int] = {}

    def list(self) -> dict[str, int]:
        return {n: os.path.getsize(os.path.join(self.dir, n)) for n in os.listdir(self.dir) if os.path.isfile(os.path.join(self.dir, n))}

    def read(self, name: str, off: int, n: int) -> bytearray:
        fd = self._fds.get(name)
        if fd is None:
            fd = self._fds[name] = os.open(os.path.join(self.dir, name), os.O_RDONLY)
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = os.preadv(fd, [view[got : got + (64 << 20)]], off + got)
            if k <= 0:
                raise IOError(f"short read of {name}")
            got += k
        # Unified memory: do not let the page cache hold what is about to live on the GPU.
        try:
            os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        return buf


class RemoteSource:
    def __init__(self, host: str, port: int) -> None:
        self.sock = socket.create_connection((host, port), timeout=600)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 << 20)

    def _call(self, request: dict) -> bytearray:
        body = json.dumps(request).encode()
        self.sock.sendall(struct.pack("<I", len(body)) + body)
        head = self._recv(8)
        (n,) = struct.unpack("<Q", head)
        if n == (1 << 64) - 1:
            raise IOError(f"weight server refused {request}")
        return self._recv(n)

    def _recv(self, n: int) -> bytearray:
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = self.sock.recv_into(view[got:], min(n - got, 16 << 20))
            if k == 0:
                raise IOError("weight server closed the connection")
            got += k
        return buf

    def list(self) -> dict[str, int]:
        return json.loads(bytes(self._call({"op": "list"})))

    def read(self, name: str, off: int, n: int) -> bytearray:
        return self._call({"op": "read", "file": name, "off": off, "len": n})


def open_source(spec: str):
    if spec.startswith("tcp://"):
        host, port = spec[6:].rsplit(":", 1)
        return RemoteSource(host, int(port))
    return LocalSource(spec)


class Shards:
    """Every tensor of a directory of safetensors shards, readable whole or by leading rows."""

    def __init__(self, source) -> None:
        self.source = source
        self.tensors: dict[str, tuple[str, str, list[int], int]] = {}
        for name in sorted(source.list()):
            if not name.endswith(".safetensors"):
                continue
            (n,) = struct.unpack("<Q", bytes(source.read(name, 0, 8)))
            header = json.loads(bytes(source.read(name, 8, n)))
            for key, info in header.items():
                # The first file (in name order) to hold a tensor wins, so a file can override packed shards.
                if key != "__metadata__" and key not in self.tensors:
                    self.tensors[key] = (name, info["dtype"], info["shape"], 8 + n + info["data_offsets"][0])

    def __contains__(self, key: str) -> bool:
        return key in self.tensors

    def shape(self, key: str) -> list[int]:
        return self.tensors[key][2]

    def read(self, key: str, rows: tuple[int, int] | None = None) -> torch.Tensor:
        name, dtype, shape, off = self.tensors[key]
        item = _ITEM[dtype]
        if rows is not None:
            row_bytes = item
            for d in shape[1:]:
                row_bytes *= d
            first, last = rows
            off, shape = off + first * row_bytes, [last - first, *shape[1:]]
        count = 1
        for d in shape:
            count *= d
        if count == 0:
            return torch.empty(shape, dtype=_DTYPES[dtype])
        buf = self.source.read(name, off, count * item)
        return torch.frombuffer(buf, dtype=torch.uint8).view(_DTYPES[dtype]).reshape(shape)
