"""Enter the installed console only after this child's fixture is ready."""

import runpy
import socket
import sys

import httpx2


def main() -> None:
    bootstrap, target, *args = sys.argv[1:]
    try:
        fixture = runpy.run_path(bootstrap)
        forbidden = fixture.get("forbidden")
        connect_guard = fixture.get("connect_guard")
        factory = fixture.get("mock_transport")
        if (
            socket.getaddrinfo is not forbidden
            or socket.create_connection is not forbidden
            or (
                connect_guard is not None and socket.socket.connect is not connect_guard
            )
            or not callable(factory)
            or httpx2.AsyncHTTPTransport is not factory
            or not isinstance(factory(), httpx2.MockTransport)
        ):
            raise RuntimeError("Decisions fixture guards are missing")
    except Exception as error:
        raise SystemExit(
            f"Decisions offline bootstrap failed ({type(error).__name__})"
        ) from None

    if target == "--python":
        from judgmentllm import run_live

        config, store = args
        print(run_live(config, store=store).model_dump_json())
    else:
        sys.argv = [target, *args]
        runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
