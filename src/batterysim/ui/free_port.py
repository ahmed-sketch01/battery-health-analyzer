"""Print the first free local port from 8501 (used by Voltwise.bat when an old server still holds 8501)."""

from __future__ import annotations

import socket


def _in_use(port: int) -> bool:
    # Something already answers on this port (IPv4 or IPv6 localhost)?
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.3)
                if s.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            pass
    # Can we bind on all interfaces, as Streamlit does?
    with socket.socket() as s:
        try:
            s.bind(("", port))
        except OSError:
            return True
    return False


def free_port(start: int = 8501, stop: int = 8521) -> int | None:
    return next((p for p in range(start, stop) if not _in_use(p)), None)


if __name__ == "__main__":
    p = free_port()
    print(p if p is not None else "")
