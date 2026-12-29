#!/usr/bin/env python3
# Added for the 4-Spark port (not part of the SandAI release).
"""Read-only weight server for the other Sparks: serves byte ranges of the files directly inside one directory.

    wserver.py <directory> <bind-address> <port>

Bind it to the cluster-link address only (10.0.0.1). Protocol: see inference/infra/source.py.
"""
import json
import os
import socket
import struct
import sys
import threading

REFUSED = struct.pack("<Q", (1 << 64) - 1)


def serve(conn: socket.socket, directory: str, files: dict) -> None:
    fds = {}
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32 << 20)
        while True:
            head = conn.recv(4, socket.MSG_WAITALL)
            if len(head) < 4:
                return
            (n,) = struct.unpack("<I", head)
            if n > 4096:
                return
            request = json.loads(conn.recv(n, socket.MSG_WAITALL))
            if request.get("op") == "list":
                body = json.dumps(files).encode()
                conn.sendall(struct.pack("<Q", len(body)) + body)
                continue
            name, off, length = request.get("file"), int(request.get("off", -1)), int(request.get("len", -1))
            if request.get("op") != "read" or name not in files or off < 0 or length < 0 or off + length > files[name]:
                conn.sendall(REFUSED)
                continue
            fd = fds.get(name)
            if fd is None:
                fd = fds[name] = os.open(os.path.join(directory, name), os.O_RDONLY)
            conn.sendall(struct.pack("<Q", length))
            sent = 0
            while sent < length:
                k = os.sendfile(conn.fileno(), fd, off + sent, min(length - sent, 1 << 30))
                if k <= 0:
                    return
                sent += k
            try:  # the head's memory is for its own share of the model, not for a page cache of the others'
                os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    except (OSError, ValueError):
        pass
    finally:
        for fd in fds.values():
            os.close(fd)
        conn.close()


def main() -> None:
    directory, address, port = os.path.realpath(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    files = {}
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and not os.path.islink(path):
            files[name] = os.path.getsize(path)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((address, port))
    server.listen(16)
    print(f"weight server: {len(files)} files of {directory} on {address}:{port}", flush=True)
    while True:
        conn, _ = server.accept()
        threading.Thread(target=serve, args=(conn, directory, files), daemon=True).start()


if __name__ == "__main__":
    main()
