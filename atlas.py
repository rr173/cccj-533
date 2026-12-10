#!/usr/bin/env python3
"""Workspace-root ``atlas`` import shim for the atlas restoration task."""

import os
import sys

_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from atlas_restore import *  # noqa: E402,F401,F403
from atlas_restore import (  # noqa: E402
    AtlasRestoreError,
    main,
    normalize_entries,
    restore_atlas,
)

if __name__ == "__main__":
    sys.exit(main())
