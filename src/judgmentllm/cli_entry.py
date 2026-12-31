"""Dispatch the small offline information protocol without loading execution."""

import json
import sys

from judgmentllm import __version__


def main() -> None:
    args = tuple(sys.argv[1:])
    if args == ("--version",):
        print(f"judgmentllm {__version__}")
        return
    if args == ("--capabilities",):
        from judgmentllm.cli_information import optional_protocols

        print(json.dumps(optional_protocols()))
        return

    if args in {
        ("installed-identity", "--json"),
        ("installed-identity", "--managed", "--json"),
        ("capabilities", "--json"),
        ("inspection-identity", "--json"),
    }:
        from judgmentllm.cli_envelope import ControlEnvelope, ControlError, Diagnostic
        from judgmentllm.cli_information import (
            execution_capabilities,
            inspection_identity_snapshot,
        )
        from judgmentllm.installed_identity import (
            read_installed_identity,
            read_managed_installation,
        )
        from judgmentllm.lifecycle_errors import LifecycleError
        from judgmentllm.models import StrictModel

        command = args[0]
        error = None
        result: StrictModel | None = None
        exit_code = 0
        try:
            if command == "inspection-identity":
                result = inspection_identity_snapshot()
            elif command == "capabilities":
                result = execution_capabilities()
            elif "--managed" in args:
                result = read_managed_installation()
            else:
                result = read_installed_identity()
        except LifecycleError as exc:
            error = ControlError(
                category=exc.category, message=exc.message, retryable=exc.retryable
            )
            exit_code = (
                2
                if exc.category
                in {
                    "validation",
                    "usage",
                    "unsupported_capability",
                    "retry_account_unverified",
                    "not_found",
                }
                else 1
            )
        except KeyboardInterrupt:
            error = ControlError(
                category="interrupted",
                message="Operation interrupted; inspect the durable run before resuming.",
                retryable=False,
            )
            exit_code = 130
        except Exception:
            error = ControlError(
                category="internal",
                message="The operation failed unexpectedly; durable run evidence was retained.",
                retryable=False,
            )
            exit_code = 1
        if error is not None:
            print(
                Diagnostic(
                    event="diagnostic", category=error.category, message=error.message
                ).model_dump_json(),
                file=sys.stderr,
            )
        frame = ControlEnvelope(
            command=command,
            status="error" if error is not None else "ok",
            artifacts={},
            data=result.model_dump(mode="json") if result is not None else {},
            error=error,
        )
        print(
            json.dumps(
                frame.model_dump(mode="json"), ensure_ascii=True, separators=(",", ":")
            )
        )
        if exit_code:
            raise SystemExit(exit_code)
        return

    from judgmentllm.cli import app

    app()
