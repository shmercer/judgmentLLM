#!/usr/bin/env python3
"""Install a verified local wheel set into a new Windows virtual environment."""

from __future__ import annotations

import runpy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

if __name__ == "__main__":
    # Load the companion by its exact path, including when invoked with Python -I.
    companion = Path(__file__).with_name("install_linux.py")
    try:
        installer = runpy.run_path(str(companion))
    except OSError:
        sys.exit(
            "Installation failed: keep install_linux.py beside install_windows.py in the supplied bundle"
        )
    main = cast("Callable[[str, str | None], int]", installer["main"])
    sys.exit(main("win32", __doc__))
