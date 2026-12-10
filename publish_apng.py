#!/usr/bin/env python3
"""Convenience root entry named after the main function."""

import os
import sys

_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from apng_publish import (  # noqa: E402
    ApngPublishError,
    PublishError,
    PublishResult,
    main,
    publish_apng,
)

publish = publish_apng

__all__ = ["ApngPublishError", "PublishError", "PublishResult", "main",
           "publish", "publish_apng"]

if __name__ == "__main__":
    sys.exit(main())
