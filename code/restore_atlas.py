#!/usr/bin/env python3
"""Compatibility entry: :func:`restore_atlas` lives in ``atlas_restore.py``
in this same directory.  This module exists so callers can import either
name (``atlas_restore`` or ``restore_atlas``) and run either file directly,
including under ``python3 -I`` where the script directory is not on
``sys.path``."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from atlas_restore import (  # noqa: E402
    AtlasRestoreError,
    RestoreError,
    main,
    normalize_entries,
    restore_atlas,
)
from atlas_restore import (  # noqa: E402
    extract_atlas,
    recover_atlas,
    restore,
    restore_assets,
    restore_sprites,
    unpack_atlas,
)

__all__ = [
    "AtlasRestoreError", "RestoreError", "main", "normalize_entries",
    "restore_atlas", "restore", "restore_assets", "restore_sprites",
    "unpack_atlas", "extract_atlas", "recover_atlas",
]

if __name__ == "__main__":
    sys.exit(main())
