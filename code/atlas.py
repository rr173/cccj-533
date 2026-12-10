#!/usr/bin/env python3
"""Compatibility shim: ``import atlas`` -> the atlas restoration entry.

Canonical implementation: ``atlas_restore.py`` in this same directory.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from atlas_restore import *  # noqa: E402,F401,F403
from atlas_restore import (  # noqa: E402
    AtlasRestoreError,
    main,
    normalize_entries,
    restore_atlas,
)

if __name__ == "__main__":
    sys.exit(main())
