"""Allow a deep install path for the bundled interpreter's own dependencies."""

from __future__ import annotations

import ntpath
import sys


def _package_path(entry: str, runtime: str) -> str:
    packages = ntpath.join(runtime, "Lib", "site-packages")
    if not ntpath.isabs(packages) or ntpath.normcase(entry) != ntpath.normcase(packages):
        return entry
    path = ntpath.normpath(packages)
    if path.startswith(("\\\\?\\", "\\\\.\\")):
        return entry
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


# Installed as runtime/python/sitecustomize.py *after* pip completes. Leave
# the application root, user data, stdlib and all other import entries alone.
if __name__ == "sitecustomize" and sys.platform == "win32":
    _runtime = ntpath.dirname(ntpath.abspath(__file__))
    sys.path[:] = [_package_path(path, _runtime) for path in sys.path]
