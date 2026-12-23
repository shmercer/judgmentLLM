"""Stage a disposable arm64 compatibility candidate for managed acceptance."""

import argparse
import json
import platform
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    options = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("The candidate must be staged on a native macOS arm64 host.")
    source = options.source.resolve(strict=True)
    if (source / ".git").exists():
        parser.error("Stage only a disposable source archive.")
    runtime = source / "src" / "judgmentllm" / "persistence" / "authority_runtime.py"
    text = runtime.read_text(encoding="utf-8")
    marker = "_COMPATIBLE_PROFILES = {\n"
    entry = (
        '    ("darwin", "arm64"): _RuntimePolicy(\n'
        '        "darwin", "arm64", "apfs", (3, 12, 15), (3, 13, 0), (3, 53, 1), (3, 54, 0)\n'
        "    ),\n"
    )
    if text.count(marker) != 1:
        parser.error(
            "The candidate policy no longer matches the reviewed staging point."
        )
    if entry not in text:
        if '("darwin", "arm64"):' in text:
            parser.error("The installed arm64 policy differs from this witness.")
        runtime.write_text(text.replace(marker, marker + entry), encoding="utf-8")
    elif text.count(entry) != 1:
        parser.error("The reviewed arm64 policy must occur once.")
    print(json.dumps({"candidate_policy": entry.strip(), "runtime_file": runtime.name}))


if __name__ == "__main__":
    main()
