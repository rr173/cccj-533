#!/usr/bin/env python3
"""Workspace-root compatibility alias for ``apng_publisher``."""

import os
import sys

_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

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

if __name__ == "__main__":
    sys.exit(main())
