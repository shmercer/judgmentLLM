"""Disposable Linux observer for one exact-candidate installed CLI/R gate."""

import ctypes
import os
import re
import runpy
import select
import signal
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

from verify import ROOT, offline_environment

CREATE, CLOSE_WRITE, ISDIR, OVERFLOW = 0x100, 0x08, 0x40000000, 0x4000
EVENT = struct.Struct("iIII")
NUMBERED = re.compile(
    rb"(?:stdout-([1-9][0-9]{0,2})\.json|stderr-([1-9][0-9]{0,2})\.jsonl)"
)
SPECIAL = {
    b"batch-terminal-full": 1001,
    b"batch-terminal-minimal": 1002,
    b"batch-missing": 1003,
}
TIMEOUT_EXIT = 124


def report(marks, started, stopped, status, overflow):
    # A span is closed only after both redirections have been write-closed.
    spans = []
    for step, (created, closed) in marks.items():
        if not created:
            continue
        complete = created.keys() == closed.keys() and len(closed) == 2
        spans.append(
            (
                min(created.values()),
                max(closed.values()) if complete else stopped,
                step,
                complete,
            )
        )
    spans.sort()
    finished = [span for span in spans if span[3]]
    active = [span for span in spans if not span[3]]
    durations = sorted(end - start for start, end, _, _ in finished)
    unmatched_close = any(
        closed.keys() - created.keys() for created, closed in marks.values()
    )
    covered, previous_end = 0.0, started
    gaps = []
    for start, end, _, _ in spans:
        if start > previous_end:
            gaps.append((previous_end, start))
        covered += max(0.0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    gaps.append((previous_end, stopped))
    gap_start, gap_end = max(gaps, key=lambda gap: gap[1] - gap[0])
    print(
        f"gate_status={status} wall_s={stopped - started:.3f} "
        f"closed={len(finished)} open={len(active)} observed_s={covered:.3f} "
        f"longest_uncovered_s={gap_end - gap_start:.3f} "
        f"uncovered_start_s={gap_start - started:.3f} "
        f"overflow={int(overflow)} unmatched_close={int(unmatched_close)}"
    )
    if durations:
        p95 = durations[(95 * len(durations) - 1) // 100]
        print(
            f"closed_median_s={statistics.median(durations):.3f} closed_p95_s={p95:.3f}"
        )

    def row(label, span):
        start, end, step, complete = span
        state = "closed" if complete else "open"
        print(
            f"{label} step={step} state={state} start_s={start - started:.3f} "
            f"elapsed_s={end - start:.3f}"
        )

    for span in sorted(finished, key=lambda span: span[1] - span[0], reverse=True)[:5]:
        row("slow", span)
    for span in finished[-5:]:
        row("recent", span)
    if len(active) > 1:
        row("oldest_open", active[0])
    if active:
        row("last_open", active[-1])


def observe(command, output, environment):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify initialization failed")
    watches = {}
    marks = {}
    overflow = False

    def watch(path, special_step=0):
        wd = libc.inotify_add_watch(fd, os.fsencode(path), CREATE | CLOSE_WRITE)
        if wd < 0:
            raise OSError(ctypes.get_errno(), "inotify watch failed")
        watches[wd] = special_step

    def drain():
        nonlocal overflow
        while True:
            try:
                events = os.read(fd, 65536)
            except BlockingIOError:
                return
            now = time.monotonic()
            offset = 0
            while offset < len(events):
                wd, mask, _, size = EVENT.unpack_from(events, offset)
                offset += EVENT.size
                name = events[offset : offset + size].split(b"\0", 1)[0]
                offset += size
                if mask & OVERFLOW:
                    overflow = True
                    continue
                if wd not in watches or not mask & (CREATE | CLOSE_WRITE):
                    continue
                special_step = watches[wd]
                if mask & ISDIR:
                    if not special_step and mask & CREATE and name in SPECIAL:
                        watch(output / os.fsdecode(name), SPECIAL[name])
                    continue
                if special_step:
                    if name not in (b"hard-death.stdout", b"hard-death.stderr"):
                        continue
                    step = special_step
                elif name in (b"v2-preview.txt", b"v2-preview.stderr"):
                    step = 1000
                elif match := NUMBERED.fullmatch(name):
                    step = int(match[1] or match[2])
                else:
                    continue
                created, closed = marks.setdefault(step, ({}, {}))
                if mask & CREATE:
                    created.setdefault(name, now)
                if mask & CLOSE_WRITE:
                    closed[name] = now

    try:
        watch(output)
        started = time.monotonic()
        child = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        while child.poll() is None:
            if select.select([fd], [], [], 0.05)[0]:
                drain()
        # Snapshot before hosted PID 1 exits and closes surviving descendants'
        # redirections, including those in independent sessions.
        drain()
        stopped = time.monotonic()
        code = child.returncode
    finally:
        os.close(fd)
    report(
        marks, started, stopped, "timeout" if code == TIMEOUT_EXIT else code, overflow
    )
    return code if code >= 0 else 128 - code


def run_gate(output):
    gate = ROOT / "scripts/cli_lifecycle_r_gate.py"
    sys.argv = [str(gate), "--output", str(output)]
    try:
        runpy.run_path(str(gate), run_name="__main__")
    except subprocess.TimeoutExpired:
        return TIMEOUT_EXIT
    return 0


def stop(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--gate":
        raise SystemExit(run_gate(sys.argv[2]))
    if os.getppid() != 1:
        raise SystemExit("Hosted PID namespace supervisor required")
    signal.signal(signal.SIGTERM, stop)
    try:
        # Leave scratch on the disposable runner until namespace teardown.
        scratch = Path(mkdtemp(prefix="jllm-")).resolve()
        environment = offline_environment(scratch)
        output = scratch / "cli-r"
        output.mkdir()
        raise SystemExit(
            observe(
                [sys.executable, __file__, "--gate", str(output)],
                output,
                environment,
            )
        )
    except KeyboardInterrupt:
        print("gate_status=cancelled")
        raise SystemExit(130) from None
