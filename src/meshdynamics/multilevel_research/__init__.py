"""v0.6 physics-aware multilevel solver research package (H1).

All physics, contract, verification and subprocess plumbing are reused untouched from the
frozen v0.1-v0.5 sources; this package only adds new linear-algebra mechanisms.
"""

from .freeze_guard import verify_v05_root_lock

__all__ = ["verify_v05_root_lock"]
