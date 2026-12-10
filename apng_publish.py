#!/usr/bin/env python3
"""Workspace-root shim for the APNG publishing entry.

Canonical implementation: ``code/apng_publish.py``.  This file exists so
``import apng_publish`` works when Python is launched from /workspace or a
test placed at the repository root.
"""

import os
import sys

_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from apng_publish import (  # noqa: E402
    ApngPublishError,
    ApngPublisher,
    FrameSpec,
    PublishError,
    PublishResult,
    Publisher,
    build_apng,
    create_apng,
    decode_png_rgba8,
    encode_delay,
    main,
    make_apng,
    publish,
    publish_apng,
    publish_streams,
    release_apng,
    write_apng,
)

__all__ = [
    "ApngPublishError",
    "ApngPublisher",
    "FrameSpec",
    "PublishError",
    "PublishResult",
    "Publisher",
    "build_apng",
    "create_apng",
    "decode_png_rgba8",
    "encode_delay",
    "main",
    "make_apng",
    "publish",
    "publish_apng",
    "publish_streams",
    "release_apng",
    "write_apng",
]

if __name__ == "__main__":
    sys.exit(main())
