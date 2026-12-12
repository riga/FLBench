"""
Generic helpers for convenience across the codebase.
"""

from __future__ import annotations

__all__ = [
    "DotDict",
    "get_arg_names",
    "get_default_args",
]

import copy
import inspect

from flbench._types import Any, Callable, Self, cast


class DotDict[K, V](dict[K, V]):
    """
    Dictionary with attribute access to items.
    """

    @classmethod
    def wrap(cls, *args: Any, **kwargs: Any) -> Self:
        """
        Creates a `DotDict` from *args* and *kwargs*, recursively converting nested dicts.
        """
        def wrap(d: Any) -> Any:
            return cls((k, wrap(v)) for k, v in d.items()) if isinstance(d, dict) else d

        return wrap(dict(*args, **kwargs))

    def unwrap(self) -> dict[K, Any]:
        """
        Returns a copy with all nested `DotDict`'s converted to plain dictionaries.
        """
        def unwrap(d: Any) -> Any:
            return {k: unwrap(v) for k, v in d.items()} if isinstance(d, dict) else copy.deepcopy(d)

        return unwrap(self)

    def __getattr__(self, attr: str) -> V:
        try:
            return self[cast(K, attr)]
        except KeyError as e:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'") from e

    def __setattr__(self, attr: str, value: V) -> None:
        self[cast(K, attr)] = value

    def __delattr__(self, attr: str) -> None:
        try:
            del self[cast(K, attr)]
        except KeyError as e:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'") from e

    def copy(self) -> Self:
        return copy.deepcopy(self)


def get_arg_names(func: Callable[..., Any] | type) -> set[str]:
    """
    Names of arguments of *func* or a class's `__init__`, without `*args` and `**kwargs`.
    """
    return {
        name
        for name, param in inspect.signature(func).parameters.items()
        if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }


def get_default_args(func: Callable[..., Any]) -> DotDict[str, Any]:
    """
    Default values of all arguments of *func* that have one.
    """
    return DotDict(
        (name, param.default)
        for name, param in inspect.signature(func).parameters.items()
        if param.default is not inspect.Parameter.empty
    )
