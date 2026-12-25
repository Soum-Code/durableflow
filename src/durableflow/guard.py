"""Blocks external network access while an offline replay is running.

This is the second line of defence. The first is structural: offline replay
never calls a tool function. The guard catches a model callable, or code inside
the agent itself, that tries to reach an external service.

It is process-wide and fails closed: an attempt from any thread is blocked and
fails the replay, because SDKs often resolve names on worker threads. Loopback
stays open so a local model server can be used offline.

Not covered: subprocesses, C libraries with their own sockets (gRPC, uvloop), and
proxies listening on loopback.
"""

from __future__ import annotations

import ipaddress
import socket
import ssl
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from durableflow.errors import LiveCallBlockedError

_ADDRESS_EVENTS = frozenset({"socket.connect", "socket.sendto", "socket.sendmsg"})
_LOOKUP_EVENTS = frozenset({"socket.getaddrinfo", "socket.gethostbyname"})

_lock = threading.Lock()
_active: list[list[str]] = []
_installed = False


def _is_local(host: object) -> bool:
    if isinstance(host, (bytes, bytearray)):
        host = host.decode("ascii", "replace")
    if host is None or host in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return False


def _check_host(host: object) -> None:
    if not _active or _is_local(host):
        return
    for attempts in list(_active):
        attempts.append(str(host))
    raise LiveCallBlockedError(f"offline replay blocked a connection to {host!r}")


def _check_address(address: object) -> None:
    # None is an already-connected socket; a string is a Unix domain socket.
    if isinstance(address, tuple):
        _check_host(address[0])


def _audit(event: str, args: tuple[object, ...]) -> None:
    if event in _ADDRESS_EVENTS:
        _check_address(args[1])
    elif event in _LOOKUP_EVENTS:
        _check_host(args[0])


def _check_peer(sock: Any) -> None:
    if _active:
        try:
            address = sock.getpeername()
        except OSError:
            return  # not connected, so there is no peer to reach
        _check_address(address)


def _guard_open_connections() -> None:
    """Cover connections opened before the replay, such as an SDK's pool.

    Sending on one raises no audit event, so the send methods are wrapped.
    """

    def checked(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            _check_peer(self)
            return original(self, *args, **kwargs)

        return wrapper

    for owner, names in (
        (socket.socket, ("send", "sendall", "sendmsg")),
        (ssl.SSLSocket, ("send", "sendall", "write")),
    ):
        for name in names:
            if hasattr(owner, name):  # Windows has no sendmsg
                setattr(owner, name, checked(getattr(owner, name)))


def _guard_windows_asyncio() -> None:
    """Cover asyncio's Windows event loop, which bypasses the socket module."""
    if sys.platform != "win32":
        return
    from asyncio import windows_events

    proactor: Any = windows_events.IocpProactor

    def checked(original: Callable[..., Any], position: int) -> Callable[..., Any]:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            _check_address(args[position] if len(args) > position else kwargs.get("addr"))
            return original(self, *args, **kwargs)

        return wrapper

    def checked_send(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(self: Any, conn: Any, *args: Any, **kwargs: Any) -> Any:
            _check_peer(conn)
            return original(self, conn, *args, **kwargs)

        return wrapper

    proactor.send = checked_send(proactor.send)
    proactor.connect = checked(proactor.connect, 1)  # connect(conn, address)
    proactor.sendto = checked(proactor.sendto, 3)  # sendto(conn, buf, flags=0, addr=None)


@contextmanager
def block_network() -> Iterator[list[str]]:
    """Block non-loopback sockets process-wide; yields the hosts attempted."""
    global _installed
    attempts: list[str] = []
    with _lock:
        if not _installed:
            # Audit hooks cannot be removed, so everything is installed once
            # and does nothing while no replay is active.
            sys.addaudithook(_audit)
            _guard_open_connections()
            _guard_windows_asyncio()
            _installed = True
        _active.append(attempts)
    try:
        yield attempts
    finally:
        with _lock:
            # Remove by identity: two active lists can compare equal.
            _active[:] = [item for item in _active if item is not attempts]
