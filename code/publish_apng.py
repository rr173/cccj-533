#!/usr/bin/env python3
"""Compatibility module named after the main publisher function."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from apng_publish import *  # noqa: E402,F401,F403
from apng_publish import (  # noqa: E402
    ApngPublishError,
    ApngPublisher,
    FrameSpec,
    PublishError,
    PublishResult,
    Publisher,
    main,
    publish_apng,
)

publish = publish_apng

__all__ = [
    "ApngPublishError",
    "ApngPublisher",
    "FrameSpec",
    "PublishError",
    "PublishResult",
    "Publisher",
    "main",
    "publish",
    "publish_apng",
]

if __name__ == "__main__":
    sys.exit(main())
