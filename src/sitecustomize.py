"""Make TensorFlow's CUDA libraries discoverable in a uv venv on Linux.

The TensorFlow wheel loads some CUDA libraries by soname (e.g.
``libcusolver.so.11``) that are not in its RUNPATH. Preload the libraries
shipped by the ``nvidia-*-cu12`` wheels so TensorFlow can find them without
requiring a system CUDA installation or LD_LIBRARY_PATH tweaks.
"""

import ctypes
import sysconfig
from pathlib import Path

_site_packages = Path(sysconfig.get_paths()["purelib"])
_nvidia = _site_packages / "nvidia"
# These directories are missing from the TensorFlow wheel's RUNPATH.
for _package in ("cusolver", "curand", "cuda_nvrtc"):
    for _lib in sorted((_nvidia / _package / "lib").glob("*.so*")):
        try:
            ctypes.CDLL(str(_lib), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
