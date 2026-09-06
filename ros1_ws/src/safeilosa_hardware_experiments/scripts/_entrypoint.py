#!/usr/bin/env python3
"""Locate the repository and run one hardware-pipeline tool.

Catkin installs wrapper scripts into ``devel``/``install``.  The real tools
remain in the repository, so the repository root is supplied explicitly by
``SAFEILOSA_REPO_ROOT`` or discovered from the source-tree path.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def repository_root() -> Path:
    configured = os.environ.get("SAFEILOSA_REPO_ROOT")
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.extend([Path.cwd(), Path(__file__).resolve(), *Path(__file__).resolve().parents])
    for candidate in candidates:
        root = candidate if candidate.is_dir() else candidate.parent
        if (root / "ILoSA").is_dir() and (root / "experiments" / "hardware").is_dir():
            return root.resolve()
    raise SystemExit(
        "Cannot locate the Safe-ILoSA repository. Export "
        "SAFEILOSA_REPO_ROOT=/absolute/path/to/final_safeilosa."
    )


def run(tool: str) -> None:
    root = repository_root()
    target = root / "experiments" / "hardware" / tool
    if not target.is_file():
        raise SystemExit("missing hardware tool: {}".format(target))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
