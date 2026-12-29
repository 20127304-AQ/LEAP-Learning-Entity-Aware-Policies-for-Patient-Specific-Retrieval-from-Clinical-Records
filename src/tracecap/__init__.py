"""Legacy import shim (v0.5.0): the package was renamed `tracecap` -> `leap` (TRACE-CAP -> LEAP).

`import tracecap`, `import tracecap.cli`, `from tracecap.common import TraceCapError`, `tracecap.vendored.temporal`, ...
all resolve to the SAME module objects as `leap.<name>` (no duplicate modules, identical classes), so scripts written
for v0.3.0 / v0.4.0 keep working. New code should import `leap`.
"""
import importlib
import importlib.abc
import importlib.util
import sys

import leap as _leap
from leap import *  # noqa: F401,F403
from leap import LABEL, LEGACY_LABEL, __version__  # noqa: F401

_OLD, _NEW = "tracecap.", "leap."


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module):          # the target module is already executed
        return None

    # `python -m tracecap.cli` (runpy) executes the target's code as __main__ with package `tracecap`; relative
    # imports then resolve through this shim to the same `leap.*` module objects.
    def get_code(self, fullname):
        spec = importlib.util.find_spec(self.target)
        return spec.loader.get_code(self.target)

    def is_package(self, fullname):
        return importlib.util.find_spec(self.target).submodule_search_locations is not None


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_OLD):
            return None
        new = _NEW + fullname[len(_OLD):]
        if importlib.util.find_spec(new) is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new))


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())


def __getattr__(name):                       # tracecap.cli etc. as attributes after `import tracecap`
    try:
        return importlib.import_module(_OLD + name)
    except ImportError as e:
        raise AttributeError(name) from e
