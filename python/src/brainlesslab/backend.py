"""Explicit process-local Quadrants lifecycle and conservative memory admission."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from functools import lru_cache
from pathlib import Path

from .specs import ExecutionSpec, NumericalPolicy

_key: tuple[object, ...] | None = None
_program: object | None = None


@lru_cache(maxsize=1)
def runtime_fingerprint() -> str:
    distribution = importlib.metadata.distribution("quadrants")
    hashes = {
        f.as_posix(): hashlib.sha256(
            Path(str(distribution.locate_file(f))).read_bytes()
        ).hexdigest()
        for f in distribution.files or ()
        if f.as_posix().endswith((".py", ".so", ".dylib", ".pyd", ".dll"))
    }
    payload = {"version": distribution.version, "files": hashes}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _cuda_device_info(qd: object) -> dict[str, object]:
    info: dict[str, object] = {}
    lang = getattr(qd, "lang", None)
    impl = getattr(lang, "impl", None)
    get_cc = getattr(impl, "get_cuda_compute_capability", None)
    if callable(get_cc):
        try:
            capability = get_cc()
        except (RuntimeError, AttributeError, OSError):
            capability = None
        if isinstance(capability, int):
            info["compute_capability"] = capability
    return info


def initialise(execution: ExecutionSpec, numerics: NumericalPolicy) -> dict[str, object]:
    import quadrants as qd

    global _key, _program
    if execution.backend == "metal" and numerics.dtype != "float32":
        raise ValueError("Metal requires Float32; select an explicit NumericalPolicy")
    arch_map = {"cpu": qd.cpu, "metal": qd.metal, "cuda": qd.cuda}
    if execution.backend not in arch_map:
        raise ValueError(
            f"unsupported backend {execution.backend!r}; expected 'cpu', 'metal', or 'cuda'"
        )
    if execution.backend == "cuda" and numerics.dtype == "float64":
        ext_supported = getattr(qd, "is_extension_supported", None) or getattr(
            getattr(qd.lang, "misc", None), "is_extension_supported", None
        )
        data64 = getattr(getattr(qd, "extension", None), "data64", None)
        if callable(ext_supported) and data64 is not None and not ext_supported(qd.cuda, data64):
            raise RuntimeError(
                "CUDA float64 (data64 extension) is not supported by this Quadrants runtime or GPU"
            )
    key = (execution.backend, numerics.dtype, execution.cpu_threads, execution.cache)
    try:
        current = qd.lang.impl.get_runtime().prog
    except qd.lang.exception.QuadrantsRuntimeError:
        current = None
    if current is _program and _key is not None:
        if key != _key:
            raise RuntimeError("a process owns one numerical runtime; use another process")
    else:
        cache = Path(os.environ.get("BRAINLESSLAB_CACHE_DIR", ".cache/quadrants"))
        cache.mkdir(parents=True, exist_ok=True)
        qd.init(
            arch=arch_map[execution.backend],
            default_fp=qd.f64 if numerics.dtype == "float64" else qd.f32,
            fast_math=False,
            enable_fallback=False,
            raise_on_templated_floats=True,
            cpu_max_num_threads=execution.cpu_threads,
            offline_cache=execution.cache,
            src_ll_cache=execution.cache,
            offline_cache_file_path=str(cache),
        )
        _key, _program = key, qd.lang.impl.get_runtime().prog
    info: dict[str, object] = {
        "quadrants_version": ".".join(map(str, qd.__version__)),
        "requested_backend": execution.backend,
        "actual_arch": str(qd.lang.impl.current_cfg().arch),
        "dtype": numerics.dtype,
        "fast_math": False,
        "cpu_threads": execution.cpu_threads,
        "cache_enabled": execution.cache,
        "runtime_fingerprint": runtime_fingerprint(),
    }
    if execution.backend == "cuda":
        cuda_info = _cuda_device_info(qd)
        if cuda_info:
            info["cuda_device"] = cuda_info
    return info


def admit_batch(per_trial_bytes: int, execution: ExecutionSpec, *, fixed_bytes: int = 0) -> int:
    available = execution.allocation_budget - fixed_bytes
    if per_trial_bytes <= 0 or available < per_trial_bytes:
        required = per_trial_bytes + fixed_bytes
        raise MemoryError(
            f"one trajectory needs at least {required} managed bytes; allocation budget is "
            f"{execution.allocation_budget}; increase memory_budget_bytes explicitly"
        )
    return min(execution.batch_size, available // per_trial_bytes)
