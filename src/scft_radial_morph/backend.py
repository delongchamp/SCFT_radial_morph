"""Array namespace and explicit stream selection."""
from contextlib import nullcontext
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
from scipy import special


@dataclass(frozen=True)
class Backend:
    xp: ModuleType
    special: ModuleType
    stream: Any = None

    def context(self):
        return nullcontext() if self.stream is None else self.stream


def get_backend(name: str, precision: str, stream: Any = None) -> Backend:
    if precision != "float64":
        raise ValueError("Use precision='float64'")
    if name == "numpy":
        if stream is not None:
            raise ValueError("A CUDA stream requires backend='cupy'")
        return Backend(np, special)
    if name != "cupy":
        raise ValueError("Use backend='numpy' or 'cupy'")
    try:
        import cupy as cp
        from cupyx.scipy import special as gpu_special
        device = cp.cuda.runtime.getDevice()
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("No CUDA device is visible")
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError("CuPy backend requires the cuda12 extra and a working CUDA driver") from exc
    stream = cp.cuda.get_current_stream() if stream is None else stream
    if not isinstance(stream, cp.cuda.Stream) and not isinstance(stream, cp.cuda.ExternalStream):
        raise TypeError("Pass a CuPy stream")
    if stream.device_id not in (-1, device):
        raise ValueError("CUDA stream belongs to a different device")
    return Backend(cp, gpu_special, stream)
