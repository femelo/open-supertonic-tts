"""Backward compatibility for modules pickled under the old package name.

The package was first called ``supertonic_tts``.  Pickled ``torch.nn.Module``
files written then (including the first release of
fdemelo/open-supertonic2-pytorch) and Lightning checkpoints refer to classes
as ``supertonic_tts.models....``.  This finder makes ``supertonic_tts`` and
its submodules resolve to the same module objects as ``open_supertonic_tts``,
so ``torch.load`` finds those classes.  It is installed when
``open_supertonic_tts`` is imported.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

_OLD = "supertonic_tts"
_NEW = "open_supertonic_tts"


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec):  # noqa: D102
        return importlib.import_module(self.target)

    def exec_module(self, module) -> None:  # noqa: D102
        pass  # already executed under its real name


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):  # noqa: D102
        if fullname != _OLD and not fullname.startswith(_OLD + "."):
            return None
        real = _NEW + fullname[len(_OLD):]
        real_spec = importlib.util.find_spec(real)
        if real_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            fullname, _AliasLoader(real),
            is_package=real_spec.submodule_search_locations is not None,
        )


def install() -> None:
    """Install the alias finder once (idempotent)."""
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
