"""Drop-in companion to the standard library :mod:`warnings`, for carnet diagnostics.

Import it in place of the builtin (``from carnet import warnings``) and call
``warnings.warn``. Unlike the builtin, the warning header is attributed to the
*caller's* code rather than to carnet internals, so a user sees the line in their own
script that triggered it; the carnet source line that raised the warning is appended to
the message for library debugging. Repeat-call suppression is left to the standard
library's own filters (e.g. the default action already prints once per call site).

The module deliberately reuses the name ``warnings`` to read as a drop-in. It still
imports the standard library module internally through an absolute import, so the two do
not shadow each other.
"""

from __future__ import annotations

import inspect
import os
import warnings  # absolute import -> stdlib warnings, not this carnet.warnings module
from importlib.util import find_spec
from pathlib import Path


def _package_root(package: str) -> Path:
    """Return the directory of ``package`` used to recognize carnet-internal frames.

    Defined first because the module-level constants below consume it at import time.
    Falls back to the directory of this module (which itself lives inside the package)
    when the package spec cannot be located.
    """
    spec = find_spec(package)
    if spec is None or spec.origin is None:
        return Path(__file__).resolve().parent

    return Path(spec.origin).resolve().parent


_PACKAGE_ROOT = _package_root("carnet")
_PACKAGE_PREFIX = f"{_PACKAGE_ROOT}{os.sep}"


def warn(message: str, category: type[Warning] = UserWarning) -> None:
    """Emit a warning attributed to the first caller outside carnet.

    The warning header points at the user's call site (the nearest frame outside the
    installed carnet package), and the carnet source line where ``warn`` was called is
    appended to the message. If the entire call chain is inside carnet, the header points
    at the outermost carnet frame instead.

    Args:
        message: Warning message shown to the user.
        category: Warning category to emit. Defaults to ``UserWarning``.
    """
    frame = inspect.currentframe()
    caller = frame.f_back if frame is not None else None
    warnings.warn(
        _format(message, caller), category, stacklevel=_resolve_stacklevel(caller)
    )


def _format(message: str, caller) -> str:
    """Append the carnet source location of the warn call to ``message``."""
    source = (
        f"{caller.f_code.co_filename}:{caller.f_lineno}"
        if caller is not None
        else __file__
    )

    return f"{message}\n[warning source: {source}]"


def _resolve_stacklevel(caller) -> int:
    """Pick the ``warnings.warn`` stacklevel that attributes the warning to the user.

    Walk the caller frames a single time and prefer the first frame *outside* carnet
    (the user's call site). If every caller is inside carnet (e.g. a purely internal call
    chain), fall back to the outermost carnet frame. ``stacklevel`` is counted from the
    ``warnings.warn`` call in :func:`warn`, whose direct caller (``frame.f_back``) is
    therefore level 2.

    Args:
        caller: The frame that called :func:`warn`, or ``None``.

    Returns:
        The ``stacklevel`` to pass to ``warnings.warn``.
    """
    stacklevel = 2
    first_outside = None
    furthest_carnet = stacklevel
    frame = caller
    while frame is not None:
        if _is_package_file(frame.f_code.co_filename):
            furthest_carnet = stacklevel
        elif first_outside is None:
            first_outside = stacklevel
        frame = frame.f_back
        stacklevel += 1

    return first_outside if first_outside is not None else furthest_carnet


def _is_package_file(filename: str) -> bool:
    """Return whether ``filename`` lives inside the installed carnet package."""
    return str(Path(filename).resolve()).startswith(_PACKAGE_PREFIX)
