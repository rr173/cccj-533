#!/usr/bin/env python3
"""Workspace-root entry shim for the atlas restoration task.

The full implementation is ``code/atlas_restore.py`` (following the PyPNG
task-module layout).  This shim makes ``import atlas_restore`` and
``python3 /workspace/atlas_restore.py`` work from the workspace root and
under isolated ``python3 -I`` invocations.
"""

import os
import sys

_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from atlas_restore import (  # noqa: E402
    AtlasRestoreError,
    RestoreError,
    main,
    normalize_entries,
    restore_atlas,
)
from atlas_restore import *  # noqa: E402,F401,F403

__all__ = [
    "AtlasRestoreError", "RestoreError", "main", "normalize_entries",
    "restore_atlas",
]

if __name__ == "__main__":
    sys.exit(main())
