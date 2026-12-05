"""Thread-local error reporting shared by the image backends.

The public image wrappers historically return ``None`` on failure, which loses
the reason. They stash it here instead so a caller that wants to explain the
failure can ask, without changing the return-value contract or importing a
specific backend module (that would create a circular import).
"""

import threading
from typing import Optional

_state = threading.local()


def set_last_image_error(message: Optional[str]) -> None:
    _state.message = message


def get_last_image_error() -> Optional[str]:
    """Reason the most recent image call on this thread failed (None on success)."""
    return getattr(_state, "message", None)
