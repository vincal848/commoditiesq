"""Deprecation: how a public name is retired without breaking anyone's code by surprise.

Policy (docs/stability.md): a public name is deprecated for at least one minor release before
it is removed; while deprecated it keeps working and warns with FutureWarning (shown to end
users by default, unlike DeprecationWarning), saying since when, when it goes, and what to use.

    @deprecated(since="0.3", removed_in="0.5", use="commoditiesq.hedging.hedge_ratio")
    def old_hedge_ratio(...): ...
"""

import functools
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T", bound=Callable[..., Any])


def deprecated(since: str, removed_in: str, use: str | None = None) -> Callable[[T], T]:
    """Mark a function or class deprecated: calling it (or instantiating it) warns."""

    def wrap(obj: T) -> T:
        name = getattr(obj, "__qualname__", repr(obj))
        message = f"{name} is deprecated since {since} and will be removed in {removed_in}"
        message += f"; use {use} instead." if use else "."

        if isinstance(obj, type):
            original = obj.__init__  # type: ignore[misc]

            @functools.wraps(original)
            def init(self: Any, *args: Any, **kwargs: Any) -> None:
                warnings.warn(message, FutureWarning, stacklevel=2)
                original(self, *args, **kwargs)

            obj.__init__ = init  # type: ignore[misc]
            obj.__deprecated__ = message  # type: ignore[attr-defined]
            return obj

        @functools.wraps(obj)
        def call(*args: Any, **kwargs: Any) -> Any:
            warnings.warn(message, FutureWarning, stacklevel=2)
            return obj(*args, **kwargs)

        call.__deprecated__ = message  # type: ignore[attr-defined]
        return call  # type: ignore[return-value]

    return wrap
