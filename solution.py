#!/usr/bin/env python3
"""Generic ``solution.py`` entry shim for the atlas restoration task.

Canonical implementation: ``code/atlas_restore.py``, primary function
``restore_atlas(stream, entries, target_dir)``.
"""

import os
import sys

_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from atlas_restore import (  # noqa: E402
    AtlasRestoreError,
    main,
    restore_atlas,
)

restore = restore_atlas

__all__ = ["AtlasRestoreError", "main", "restore", "restore_atlas"]

if __name__ == "__main__":
    sys.exit(main())
