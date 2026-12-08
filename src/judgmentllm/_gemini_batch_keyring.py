"""Read only the GNOME Secret Service item selected for a sealed Batch."""

from __future__ import annotations

import socket
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from judgmentllm.batch_models import SecretServiceItemV1


class GeminiBatchKeyringError(ValueError):
    """Fixed diagnostics that omit credentials and Secret Service identities."""


def _remaining_bus_time(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


@contextmanager
def _bounded_gemini_bus(deadline: float) -> Generator[Any]:
    from jeepney import Message, __version__, find_session_bus  # pyright: ignore[reportMissingTypeStubs]
    from jeepney.auth import BEGIN, Authenticator  # pyright: ignore[reportMissingTypeStubs]
    from jeepney.io import blocking  # pyright: ignore[reportMissingTypeStubs]

    if __version__ != "0.9.0":
        raise GeminiBatchKeyringError(
            "Gemini Batch keyring deadline requires Jeepney 0.9.0."
        )

    class DeadlineSocket(socket.socket):
        def sendall(self, data: Any, flags: int = 0, /) -> None:
            self.settimeout(_remaining_bus_time(deadline))
            super().sendall(data, flags)

        def recv(self, bufsize: int, flags: int = 0, /) -> bytes:
            self.settimeout(_remaining_bus_time(deadline))
            return super().recv(bufsize, flags)

    class DeadlineConnection(blocking.DBusConnection):
        def __init__(self, sock: socket.socket) -> None:
            try:
                super().__init__(sock)
            except BaseException:
                # The public constructor says Hello before returning. Release
                # its selector on failure, with the socket still owned below.
                with suppress(AttributeError, OSError):
                    self.close()
                raise

        def receive(self, *, timeout: float | None = None) -> Message:
            remaining = _remaining_bus_time(deadline)
            return super().receive(  # pyright: ignore[reportUnknownMemberType]
                timeout=remaining if timeout is None else min(remaining, timeout)
            )

    # Use the documented Authenticator and socket-taking connection. The
    # convenience opener switches to blocking I/O for its initial Hello.
    with DeadlineSocket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        address = cast(str, find_session_bus())
        sock.settimeout(_remaining_bus_time(deadline))
        sock.connect(address)
        auth = Authenticator()
        for request in auth:
            if request:
                sock.sendall(request)
            reply = sock.recv(1024)
            if not reply:
                raise EOFError
            auth.feed(reply)
        if not auth.authenticated:
            raise GeminiBatchKeyringError(
                "Gemini Batch could not authenticate the session bus."
            )
        sock.sendall(BEGIN)
        connection = DeadlineConnection(sock)
        with connection:
            yield connection


def _gemini_batch_key(  # pyright: ignore[reportUnusedFunction]
    selected: SecretServiceItemV1 | None,
    *,
    timeout_seconds: float = 10,
) -> tuple[SecretServiceItemV1, str]:
    return _batch_keyring_key("gemini", selected, timeout_seconds=timeout_seconds)


def openai_batch_key(
    selected: SecretServiceItemV1 | None, *, timeout_seconds: float
) -> tuple[SecretServiceItemV1, str]:
    return _batch_keyring_key("openai", selected, timeout_seconds=timeout_seconds)


def anthropic_batch_key(
    selected: SecretServiceItemV1, *, timeout_seconds: float
) -> tuple[SecretServiceItemV1, str]:
    return _batch_keyring_key("anthropic", selected, timeout_seconds=timeout_seconds)


def _batch_keyring_key(
    provider: Literal["gemini", "openai", "anthropic"],
    selected: SecretServiceItemV1 | None,
    *,
    timeout_seconds: float,
) -> tuple[SecretServiceItemV1, str]:
    """Select once for approval, or fetch the exact item already in the grant."""
    deadline = time.monotonic() + min(10, timeout_seconds)
    try:
        import jeepney  # pyright: ignore[reportMissingTypeStubs]
        import secretstorage  # pyright: ignore[reportMissingTypeStubs]
        from jeepney.io import blocking  # pyright: ignore[reportMissingTypeStubs]
    except ImportError:
        raise GeminiBatchKeyringError(
            "Gemini Batch requires the gemini-batch-keyring extra (SecretStorage and Jeepney 0.9.0)."
        ) from None

    from judgmentllm.batch_models import SecretServiceItemV1

    label = {"gemini": "Gemini", "openai": "OpenAI", "anthropic": "Anthropic"}[provider]
    dbus: Any = jeepney
    client: Any = blocking
    storage: Any = secretstorage
    bus_name = "org.freedesktop.secrets"
    service_path = "/org/freedesktop/secrets"
    service_interface = "org.freedesktop.Secret.Service"
    item_interface = "org.freedesktop.Secret.Item"
    try:
        with _bounded_gemini_bus(deadline) as connection:
            bus = client.Proxy(
                dbus.message_bus, connection, timeout=_remaining_bus_time(deadline)
            )
            (bus_id,) = bus.GetId()
            (owner,) = bus.GetNameOwner(
                bus_name, _timeout=_remaining_bus_time(deadline)
            )

            def call(message: Any) -> Any:
                reply = connection.send_and_get_reply(
                    message, timeout=_remaining_bus_time(deadline)
                )
                if (
                    reply.header.message_type == dbus.MessageType.method_return
                    and reply.header.fields.get(dbus.HeaderFields.sender) != owner
                ):
                    raise GeminiBatchKeyringError(
                        f"{label} Batch keyring service differs from the original selection."
                    )
                return reply

            if selected is None:
                service = dbus.DBusAddress(service_path, owner, service_interface)
                search = dbus.new_method_call(
                    service, "SearchItems", "a{ss}", ({"provider": provider},)
                )
                reply = call(search)
                if reply.header.message_type != dbus.MessageType.method_return:
                    raise GeminiBatchKeyringError(
                        f"{label} Batch could not select a keyring item."
                    )
                unlocked, locked = reply.body
                if len(unlocked) != 1 or locked:
                    raise GeminiBatchKeyringError(
                        f"{label} Batch requires one unlocked provider={provider} keyring item."
                    )
                (path,) = unlocked
            else:
                if (bus_id, owner) != (selected.bus_id, selected.owner):
                    raise GeminiBatchKeyringError(
                        f"{label} Batch keyring service differs from the original selection."
                    )
                path = selected.path

            class ItemConnection:
                # SecretStorage constructs calls to the well-known name. Pin them
                # to its selected owner and forbid the library's plain fallback.
                def send_and_get_reply(self, message: Any) -> Any:
                    fields = message.header.fields
                    target = (
                        fields.get(dbus.HeaderFields.path),
                        fields.get(dbus.HeaderFields.interface),
                        fields.get(dbus.HeaderFields.member),
                    )
                    allowed = target in (
                        (path, "org.freedesktop.DBus.Properties", "Get"),
                        (path, item_interface, "GetSecret"),
                    ) or (
                        target == (service_path, service_interface, "OpenSession")
                        and message.body[0] == "dh-ietf1024-sha256-aes128-cbc-pkcs7"
                    )
                    if (
                        fields.get(dbus.HeaderFields.destination) != bus_name
                        or not allowed
                    ):
                        raise GeminiBatchKeyringError(
                            f"{label} Batch requires an encrypted session for the selected item."
                        )
                    fields[dbus.HeaderFields.destination] = owner
                    return call(message)

            item = storage.Item(ItemConnection(), path)
            identity = SecretServiceItemV1(
                bus_id=bus_id, owner=owner, path=path, created=item.get_created()
            )
            if (
                selected is not None and identity != selected
            ) or item.get_attributes().get("provider") != provider:
                raise GeminiBatchKeyringError(
                    f"{label} Batch keyring item differs from the original selection."
                )
            raw = item.get_secret()
            if identity.created != item.get_created():
                raise GeminiBatchKeyringError(
                    f"{label} Batch keyring item changed during retrieval."
                )
            key = raw.decode("utf-8")
        _remaining_bus_time(deadline)
        return identity, key
    except TimeoutError:
        raise GeminiBatchKeyringError(
            f"{label} Batch keyring exchange exceeded its deadline."
        ) from None
    except GeminiBatchKeyringError:
        raise
    except Exception:
        # Never surface driver errors, message contents or keyring identities.
        raise GeminiBatchKeyringError(
            f"{label} Batch selected keyring item is unavailable."
        ) from None
