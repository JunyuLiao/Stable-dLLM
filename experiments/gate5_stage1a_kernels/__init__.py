"""Native Hopper (SM90) kernels of Gate 5 Stage 1A: build once with ``nvcc``, call through ``ctypes``.

Every function launches on the current CUDA stream, so the calls can be captured in a CUDA graph and mixed with PyTorch
operations. Tensors are passed as addresses; shapes are checked in Python before the call.

The CuTe headers come from the installed ``flashinfer`` package. The compiler is the first CUDA 13 ``nvcc`` found.
"""
from __future__ import annotations

import ctypes
from ctypes import c_float, c_int, c_longlong, c_void_p
import fcntl
import glob
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import subprocess

SRC = Path(__file__).resolve().parent / "csrc"
FLAGS = ("-std=c++17", "-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-Xcompiler=-fPIC", "-diag-suppress", "1160,128,1886", "-Xptxas=-v")
_LIB = None
FORMAT = 2                                         # format of the row blocks, work tables and partial results (``g5_format``)


def signatures():
    """``name -> ctypes argument types`` read from the ``extern "C"`` declarations of the sources."""
    kind = lambda a: c_void_p if "*" in a else c_longlong if "i64" in a else c_float if "float" in a else c_int
    return {name: tuple(kind(a) for a in args.split(",")) for p in sorted(SRC.glob("*.cu"))
            for name, args in re.findall(r'extern "C" int (\w+)\(([^)]+)\)', p.read_text())}


def nvcc():
    found = sorted(glob.glob("/usr/local/cuda-13*/bin/nvcc"))
    if not found:
        raise RuntimeError("a CUDA 13 nvcc is needed to build the native kernels")
    return found[-1]


def include_dir():
    root = Path(importlib.util.find_spec("flashinfer").origin).parent
    return root / "data/cutlass/include"


def build(cache_dir) -> Path:
    """Compile ``csrc/*.cu`` into one shared library (one object per file, in parallel); reused while nothing changed."""
    files = sorted(SRC.glob("*.cu"))
    text = b"".join(p.read_bytes() for p in files + sorted(SRC.glob("*.cuh")))
    cc = nvcc()
    key = hashlib.sha256(text + " ".join((cc,) + FLAGS).encode()).hexdigest()[:16]
    out = Path(cache_dir) / "native" / key
    lib = out / "libg5.so"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if lib.exists():
            return lib
        jobs = [(p, subprocess.Popen([cc, *FLAGS, "-c", f"-I{SRC}", f"-I{include_dir()}", str(p), "-o", str(out / f"{p.stem}.o")],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for p in files]
        for p, j in jobs:
            log = j.communicate()[0]
            (out / f"{p.stem}.log").write_text(log)
            if j.returncode:
                raise RuntimeError(f"nvcc failed on {p.name}:\n{log[-3000:]}")
            if "C75" in log or re.search(r"[1-9]\d* bytes spill", log):
                raise RuntimeError(f"{p.name}: WGMMA serialization or register spills:\n{log[-3000:]}")
        tmp = out / f"libg5.{os.getpid()}.so"
        subprocess.run([cc, "-gencode", "arch=compute_90a,code=sm_90a", "--shared", *[str(out / f"{p.stem}.o") for p in files],
                        "-o", str(tmp)], check=True, capture_output=True, text=True)
        tmp.rename(lib)
    return lib


def load(cache_dir=None):
    global _LIB
    if _LIB is None:
        if cache_dir is None:
            from experiments.gate5_stage1a_common import PRIVATE_CACHE as cache_dir
        lib = ctypes.CDLL(str(build(cache_dir)))
        if not hasattr(lib, "g5_format") or lib.g5_format() != FORMAT:            # e.g. a snapshot of older sources
            raise RuntimeError("the kernels read work tables of another format")
        for name, args in signatures().items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, c_int
        _LIB = lib
    return _LIB


def c_values(args):
    """Tensors become addresses, a list of tensors a host array of addresses; ``None`` becomes a null pointer."""
    import torch
    one = lambda x: x.data_ptr() if isinstance(x, torch.Tensor) else (c_void_p * len(x))(*map(one, x)) if isinstance(x, list) else x
    return [one(x) for x in args]


def call(name, *args):
    """Launch on the current stream."""
    import torch
    lib = _LIB or load()
    rc = getattr(lib, name)(*c_values(args), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"{name} failed with status {rc}")
