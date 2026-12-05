"""Selected, process-local GNOME Keyring credentials for the existing CLI."""

from __future__ import annotations

# pyright: reportPrivateUsage=false
import argparse
import ast
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, cast

from judgmentllm._auth import VertexAuthMode, _resolve_credentials

if TYPE_CHECKING:
    from judgmentllm.gemini_batch_models import GeminiBatchKeyringItemV1

PROVIDERS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "vertex": "JUDGMENTLLM_VERTEX_API_KEY",
    "together": "TOGETHER_API_KEY",
    "typesafe": "TYPESAFE_API_KEY",
}
_KEY_VARIABLES = (*PROVIDERS.values(), "GEMINI_API_KEY")


class KeyringError(ValueError):
    """Fixed diagnostics only; subprocess output and key values are never attached."""


def _run(command: list[str]) -> bytes:
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=10,
            env={k: v for k, v in os.environ.items() if k not in _KEY_VARIABLES},
        )
        if result.returncode == 0:
            return result.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    raise KeyringError(
        "Keyring unavailable: check secret-tool, gdbus and the unlocked desktop "
        "Secret Service session. SSH/tmux must use that same session bus."
    ) from None


def _lookup(provider: str) -> str:
    if provider not in PROVIDERS:
        raise KeyringError("Select an approved exact provider name.")
    # lookup returns only the first match; SearchItems checks ambiguity without secrets.
    metadata = _run(
        [
            "gdbus",
            "call",
            "--session",
            "--dest",
            "org.freedesktop.secrets",
            "--object-path",
            "/org/freedesktop/secrets",
            "--method",
            "org.freedesktop.Secret.Service.SearchItems",
            "{'provider': '" + provider + "'}",
        ]
    )
    try:
        parsed: object = ast.literal_eval(
            metadata.decode("utf-8").replace("objectpath ", "").replace("@ao ", "")
        )
        if type(parsed) is not tuple:
            raise ValueError
        items = cast(tuple[Any, ...], parsed)
        if (
            len(items) != 2
            or any(type(group) is not list for group in items)
            or any(
                type(path) is not str or re.fullmatch(r"/[A-Za-z0-9_/]+", path) is None
                for group in items
                for path in group
            )
        ):
            raise ValueError
    except (ValueError, SyntaxError, UnicodeError):
        raise KeyringError("Secret Service returned invalid item metadata.") from None
    unlocked, locked = cast(tuple[list[str], list[str]], items)
    if not unlocked and not locked:
        raise KeyringError("Required provider credential is missing.")
    if len(unlocked) + len(locked) != 1:
        raise KeyringError(
            "Required provider credential is ambiguous; retain one matching item."
        )
    if locked:
        raise KeyringError(
            "Required provider credential is locked; unlock it on the desktop."
        )
    raw = _run(["secret-tool", "lookup", "provider", provider])
    try:
        # secret-tool adds no newline when stdout is a pipe; never trim a stored key.
        return raw.decode("utf-8")
    except UnicodeError:
        raise KeyringError("Required provider credential is not valid text.") from None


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
        raise KeyringError("Gemini Batch keyring deadline requires Jeepney 0.9.0.")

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
            raise KeyringError("Gemini Batch could not authenticate the session bus.")
        sock.sendall(BEGIN)
        connection = DeadlineConnection(sock)
        with connection:
            yield connection


def _gemini_batch_key(  # pyright: ignore[reportUnusedFunction]
    selected: GeminiBatchKeyringItemV1 | None,
) -> tuple[GeminiBatchKeyringItemV1, str]:
    """Select once for approval, or fetch the exact item already in the grant."""
    try:
        import jeepney  # pyright: ignore[reportMissingTypeStubs]
        import secretstorage  # pyright: ignore[reportMissingTypeStubs]
        from jeepney.io import blocking  # pyright: ignore[reportMissingTypeStubs]
    except ImportError:
        raise KeyringError(
            "Gemini Batch requires the checkout's SecretStorage and Jeepney runtime."
        ) from None

    from judgmentllm.gemini_batch_models import GeminiBatchKeyringItemV1

    dbus: Any = jeepney
    client: Any = blocking
    storage: Any = secretstorage
    bus_name = "org.freedesktop.secrets"
    service_path = "/org/freedesktop/secrets"
    service_interface = "org.freedesktop.Secret.Service"
    item_interface = "org.freedesktop.Secret.Item"
    deadline = time.monotonic() + 10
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
                    raise KeyringError(
                        "Gemini Batch keyring service differs from the original selection."
                    )
                return reply

            if selected is None:
                service = dbus.DBusAddress(service_path, owner, service_interface)
                search = dbus.new_method_call(
                    service, "SearchItems", "a{ss}", ({"provider": "gemini"},)
                )
                reply = call(search)
                if reply.header.message_type != dbus.MessageType.method_return:
                    raise KeyringError("Gemini Batch could not select a keyring item.")
                unlocked, locked = reply.body
                if len(unlocked) != 1 or locked:
                    raise KeyringError(
                        "Gemini Batch requires one unlocked provider=gemini keyring item."
                    )
                (path,) = unlocked
            else:
                if (bus_id, owner) != (selected.bus_id, selected.owner):
                    raise KeyringError(
                        "Gemini Batch keyring service differs from the original selection."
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
                        raise KeyringError(
                            "Gemini Batch requires an encrypted session for the selected item."
                        )
                    fields[dbus.HeaderFields.destination] = owner
                    return call(message)

            item = storage.Item(ItemConnection(), path)
            identity = GeminiBatchKeyringItemV1(
                bus_id=bus_id, owner=owner, path=path, created=item.get_created()
            )
            if (
                selected is not None and identity != selected
            ) or item.get_attributes().get("provider") != "gemini":
                raise KeyringError(
                    "Gemini Batch keyring item differs from the original selection."
                )
            raw = item.get_secret()
            if identity.created != item.get_created():
                raise KeyringError(
                    "Gemini Batch keyring item changed during retrieval."
                )
            key = raw.decode("utf-8")
        _remaining_bus_time(deadline)
        return identity, key
    except TimeoutError:
        raise KeyringError(
            "Gemini Batch keyring exchange exceeded its deadline."
        ) from None
    except KeyringError:
        raise
    except Exception:
        # Never surface driver errors, message contents or keyring identities.
        raise KeyringError(
            "Gemini Batch selected keyring item is unavailable."
        ) from None


@contextmanager
def credentials(
    providers: Sequence[str], *, vertex_auth_mode: VertexAuthMode = "api_key"
) -> Generator[None]:
    """Expose only selected keys, restore the environment even on lookup/CLI failure."""
    if (
        not providers
        or any(p not in PROVIDERS for p in providers)
        or vertex_auth_mode not in {"api_key", "adc"}
    ):
        raise KeyringError(
            "Select approved providers and an explicit Vertex authentication mode."
        )
    names = (*_KEY_VARIABLES, "JUDGMENTLLM_VERTEX_AUTH_MODE")
    previous = {name: os.environ.get(name) for name in names}
    prior_handler = signal.getsignal(signal.SIGTERM)

    def terminate(signum: int, frame: FrameType | None) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        for name in names:
            os.environ.pop(name, None)
        for provider in dict.fromkeys(providers):
            if provider == "vertex":
                os.environ["JUDGMENTLLM_VERTEX_AUTH_MODE"] = vertex_auth_mode
                if vertex_auth_mode == "adc":
                    continue
            value = _lookup(provider)
            try:
                os.environ[PROVIDERS[provider]] = value
                _resolve_credentials(provider)
            except ValueError:
                raise KeyringError(
                    "Required provider credential is empty or malformed."
                ) from None
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        signal.signal(signal.SIGTERM, prior_handler)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["approve-gemini-batch-submit"]:
        return _approve_gemini_batch_submit(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", action="append", choices=PROVIDERS, required=True)
    parser.add_argument(
        "--vertex-auth-mode", choices=("api_key", "adc"), default="api_key"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if command[:1] == ["judgmentllm"]:
        command = command[1:]
    if not command or any(a.startswith("--keyring-provider") for a in command):
        parser.error("Supply JudgmentLLM arguments or study arguments after --.")
    if any(a.split("=", 1)[0] == "--gemini-keyring-seal" for a in command):
        parser.error(
            "Call judgmentllm batch directly for Gemini Batch keyring admission."
        )
    try:
        if sys.platform != "linux":
            raise KeyringError(
                "This launcher requires Linux with GNOME Secret Service."
            )
        if command[0] == "study":
            # No key is read here: the study executor owns authorization and lookup order.
            if command[1:2] in (["execute"], ["recover"]):
                for provider in dict.fromkeys(args.provider):
                    command.extend(("--keyring-provider", provider))
            environment = {
                k: v for k, v in os.environ.items() if k not in _KEY_VARIABLES
            }
            os.execve(
                sys.executable,
                [sys.executable, "-m", "judgmentllm.study", *command[1:]],
                environment,
            )
        else:
            with credentials(args.provider, vertex_auth_mode=args.vertex_auth_mode):
                # Replace this process: the CLI owns its exit status, signals and cleanup.
                os.execve(
                    sys.executable,
                    [
                        sys.executable,
                        "-c",
                        "from judgmentllm.cli import app; app()",
                        *command,
                    ],
                    dict(os.environ),
                )
    except (KeyringError, OSError) as error:
        sys.stderr.write(
            str(error) + "\n"
            if isinstance(error, KeyringError)
            else "Unable to start JudgmentLLM.\n"
        )
        return 2
    return 0


def _approve_gemini_batch_submit(argv: list[str]) -> int:
    from judgmentllm.gemini_batch_models import GEMINI_BATCH_CREDENTIAL_SELECTOR
    from judgmentllm.lifecycle_models import LifecycleError
    from judgmentllm.native_batch import _approve_gemini_keyring_submit

    parser = argparse.ArgumentParser(
        prog="python -m judgmentllm.keyring approve-gemini-batch-submit",
        description="Approve one sealed Gemini Developer Batch submit locally.",
    )
    parser.add_argument("--run", required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument(
        "--credential-selector",
        metavar=GEMINI_BATCH_CREDENTIAL_SELECTOR,
        required=True,
    )
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    try:
        _approve_gemini_keyring_submit(
            args.run,
            store=args.store,
            seal=args.manifest_sha256,
            selector=args.credential_selector,
            config=args.config,
        )
    except LifecycleError as error:
        sys.stderr.write(error.message + "\n")
        return 2
    sys.stdout.write("Gemini Batch submit approved.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
