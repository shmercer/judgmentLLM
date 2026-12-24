"""Check that the macOS qualification process inherited its network sandbox."""

import errno
import platform
import socket
import sys


def block_sockets(*, allow_unix: bool) -> None:
    """Fail the qualification if IP sockets can connect."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("The offline native qualification needs macOS arm64.")
    for family, loopback in (
        (socket.AF_INET, ("127.0.0.1", 9)),
        (socket.AF_INET6, ("::1", 9, 0, 0)),
    ):
        try:
            with socket.socket(family) as connection:
                connection.settimeout(1)
                denied = connection.connect_ex(loopback)
        except OSError as error:
            denied = error.errno
        if denied not in {errno.EACCES, errno.EPERM}:
            raise RuntimeError("Socket isolation was not established.")
    if allow_unix:
        client, server = socket.socketpair()
        with client, server:
            client.sendall(b"local")
            if server.recv(5) != b"local":
                raise RuntimeError("Local process communication is unavailable.")


if __name__ == "__main__":
    block_sockets(allow_unix=True)
