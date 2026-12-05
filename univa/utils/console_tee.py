"""Mirror everything printed to stdout/stderr into the session log.

The drama wizard talks to the user through ``print`` — stage banners, asset
decisions, warnings, tracebacks. None of that reached the log before, so a run
that "looked thin" in the log had actually printed plenty to the console.

Usage::

    tee = install(sess_logger)
    ...
    uninstall(tee)

Both streams are wrapped; writes are forwarded to the original stream first so
the console keeps behaving normally, then copied into the log (``│`` prefix).
"""

from __future__ import annotations

import sys
from typing import Any, Optional


class ConsoleTee:
    """File-like object that forwards writes to a stream *and* to a logger."""

    def __init__(self, stream: Any, logger: Any):
        self._stream = stream
        self._logger = logger

    # -- file-like API -------------------------------------------------
    def write(self, data: str) -> int:
        if not isinstance(data, str):
            data = str(data)
        try:
            if self._stream is not None:
                self._stream.write(data)
        except Exception:
            pass
        try:
            self._logger.log_console(data)
        except Exception:
            pass
        return len(data)

    def flush(self) -> None:
        try:
            if self._stream is not None:
                self._stream.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._stream and self._stream.isatty())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._stream.fileno()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


_installed: Optional[ConsoleTee] = None
_original: tuple = ()


def install(logger: Any) -> Optional[ConsoleTee]:
    """Start mirroring stdout/stderr into *logger*. Idempotent."""
    global _installed, _original
    if _installed is not None or logger is None:
        return _installed
    try:
        _original = (sys.stdout, sys.stderr)
        tee = ConsoleTee(sys.stdout, logger)
        sys.stdout = tee                      # type: ignore[assignment]
        sys.stderr = ConsoleTee(sys.stderr, logger)   # type: ignore[assignment]
        _installed = tee
        logger.log_console(
            "── [CONSOLE] 以下为控制台输出（原样保存，含进度/警告/报错）──\n")
        return tee
    except Exception:
        _installed = None
        return None


def uninstall(tee: Optional[ConsoleTee] = None) -> None:
    """Restore the original streams."""
    global _installed, _original
    try:
        if _original:
            sys.stdout, sys.stderr = _original
    except Exception:
        pass
    _installed = None
    _original = ()
