#!/usr/bin/env python3
"""Install a verified local wheel set into a new macOS virtual environment."""

from __future__ import annotations

import runpy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

if __name__ == "__main__":
    # Resolve the supplied companion even when invoked with Python -I.
    companion = Path(__file__).with_name("install_linux.py")
    try:
        installer = runpy.run_path(str(companion))
    except OSError:
        sys.exit(
            "Installation failed: keep install_linux.py beside install_macos.py in the supplied bundle"
        )
    main = cast("Callable[[str, str | None], int]", installer["main"])
    sys.exit(main("darwin", __doc__))
