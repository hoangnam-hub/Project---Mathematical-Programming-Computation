"""Compiles a C file of this folder into a shared library on first use and loads it.
Linux and macOS: gcc or another C compiler named cc. Windows: the compiler of the Python package ziglang."""

import ctypes
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def shared_library(name):
    src = os.path.join(HERE, name + ".c")
    lib = os.path.join(HERE, name + (".dll" if os.name == "nt" else ".so"))
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        tmp = os.path.join(HERE, "%s_%d%s" % (name, os.getpid(), os.path.splitext(lib)[1]))
        if os.name == "nt":
            try:
                import ziglang  # noqa: F401
            except ImportError:
                raise SystemExit("A C compiler is needed once. Run:  pip install ziglang")
            cmd = [sys.executable, "-m", "ziglang", "cc", "-O3", "-shared", src, "-o", tmp]
        else:
            compiler = shutil.which("gcc") or shutil.which("cc")
            if compiler is None:
                raise SystemExit("A C compiler (gcc or cc) is needed once.")
            cmd = [compiler, "-O3", "-march=native", "-shared", "-fPIC", src, "-o", tmp, "-lm"]
        subprocess.check_call(cmd)
        try:
            os.replace(tmp, lib)
        except OSError:  # another process was faster
            if not os.path.exists(lib):
                raise
    return ctypes.CDLL(lib)
