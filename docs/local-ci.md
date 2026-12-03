# Local verification

Use the [testing guide](testing-guide.md) for focused, Standard and applicable
extended checks. Use the native OS of the affected platform. A dedicated
GitHub-hosted runner runs the resource lane on its own.

On Pop!_OS, run full and resource checks one at a time. Check for existing
qualification processes before starting, including older local runners. Use a
user service to own the process tree and release its processes on stop. The
lock below serializes these commands for the current user. Run in an isolated
checkout and keep the test workload, memory ceilings and fixture deadlines
intact. The runner provides fresh test, coverage and home directories.

```bash
flock --nonblock "$XDG_RUNTIME_DIR/judgmentllm-verification.lock" \
  systemd-run --user --wait --pipe --collect \
  --unit=judgmentllm-resources --working-directory="$PWD" \
  --setenv="PATH=$PATH" -p KillMode=control-group -p RuntimeMaxSec=45min \
  -p IPAddressDeny=any -p IPAddressAllow=localhost \
  "$(command -v uv)" run --offline --no-sync python ci/verify.py resources
```

For the Standard lane, use the same lock with the unit name
`judgmentllm-standard`, `RuntimeMaxSec=90min` and the `standard` command. Let
the service finish or stop it through `systemctl --user stop` before running
another full or resource check. On another native OS, use an otherwise idle
isolated machine or runner, one measurement lane and fresh scratch storage.
