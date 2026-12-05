# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Restricted pure-data pickle loader for motion and trajectory files.

Standard :func:`pickle.load` executes arbitrary callables referenced by
``GLOBAL`` / ``STACK_GLOBAL`` / ``INST`` opcodes.  This module restricts
deserialization to plain Python containers, primitives, and non-object
NumPy arrays/scalars with bounded memory budgets so OMOMO, PARC, and robot
trajectory pickles can be validated and loaded without executing untrusted
code.
"""

from __future__ import annotations

import io
import math
import pickle
import pickletools
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from numpy._core.multiarray import _reconstruct as _np_reconstruct
    from numpy._core.multiarray import scalar as _np_scalar
    from numpy._core.numeric import _frombuffer as _np_frombuffer
except ImportError:  # NumPy 1.x fallback
    from numpy.core.multiarray import _reconstruct as _np_reconstruct  # type: ignore[no-redef]
    from numpy.core.multiarray import scalar as _np_scalar  # type: ignore[no-redef]
    from numpy.core.numeric import _frombuffer as _np_frombuffer  # type: ignore[no-redef]

DEFAULT_MAX_PICKLE_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_ARRAY_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_OPCODES = 5_000_000

_FORBIDDEN_OPCODES = frozenset(
    {
        "INST",
        "OBJ",
        "EXT1",
        "EXT2",
        "EXT4",
        "PERSID",
        "BINPERSID",
    }
)


class UnsafePickleError(ValueError):
    """Raised when a pickle stream uses disallowed opcodes, globals, or bounds."""


def _checked_array_nbytes(shape: Any, itemsize: int, max_bytes: int) -> int:
    if isinstance(shape, int):
        dims = (shape,)
    elif isinstance(shape, tuple | list):
        dims = tuple(shape)
    else:
        raise UnsafePickleError("invalid ndarray shape")
    total_elems = 1
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise UnsafePickleError(f"invalid ndarray dimension {dim!r}")
        total_elems *= dim
        if total_elems * max(1, itemsize) > max_bytes:
            raise UnsafePickleError("ndarray allocation exceeds safe byte budget")
    nbytes = total_elems * max(1, itemsize)
    if nbytes > max_bytes:
        raise UnsafePickleError("ndarray allocation exceeds safe byte budget")
    return nbytes


def _make_safe_dtype(max_array_bytes: int):
    def _safe_dtype(*args: Any, **kwargs: Any) -> np.dtype[Any]:
        dt = np.dtype(*args, **kwargs)
        if dt.hasobject:
            raise UnsafePickleError("object dtypes are disallowed in safe pickle loading")
        if int(dt.itemsize) > max_array_bytes:
            raise UnsafePickleError("dtype itemsize exceeds safe byte budget")
        return dt

    return _safe_dtype


def _make_safe_bytes_factory(max_array_bytes: int, *, mutable: bool):
    cls = bytearray if mutable else bytes

    def _safe_bytes(*args: Any) -> bytes | bytearray:
        if not args:
            return cls()
        if len(args) == 1:
            arg = args[0]
            if isinstance(arg, int):
                if arg < 0 or arg > max_array_bytes:
                    raise UnsafePickleError("bytes allocation exceeds safe byte budget")
                return cls(arg)
            if isinstance(arg, bytes | bytearray | memoryview):
                if len(arg) > max_array_bytes:
                    raise UnsafePickleError("bytes allocation exceeds safe byte budget")
                return cls(arg)
        if len(args) == 2 and isinstance(args[0], str) and isinstance(args[1], str):
            raw = args[0].encode(args[1])
            if len(raw) > max_array_bytes:
                raise UnsafePickleError("bytes allocation exceeds safe byte budget")
            return cls(raw)
        raise UnsafePickleError("disallowed bytes/bytearray constructor arguments")

    return _safe_bytes


def _safe_codecs_encode(value: Any, encoding: Any = "utf-8", errors: Any = "strict") -> bytes:
    if not isinstance(value, str) or encoding != "latin1" or errors != "strict":
        raise UnsafePickleError(f"disallowed codecs.encode arguments: encoding={encoding!r}")
    return value.encode("latin1")


def _make_safe_ndarray_factory(safe_dtype: Any, max_array_bytes: int):
    def _safe_ndarray(shape: Any, dtype: Any = float, *args: Any, **kwargs: Any) -> np.ndarray:
        if args or kwargs:
            raise UnsafePickleError("unexpected extra arguments to numpy.ndarray")
        dt = safe_dtype(dtype)
        _checked_array_nbytes(shape, int(dt.itemsize), max_array_bytes)
        return np.ndarray(shape, dtype=dt)

    return _safe_ndarray


def _make_safe_reconstruct(ndarray_token: Any, max_array_bytes: int):
    def _safe_reconstruct(subtype: Any, shape: Any, base: Any) -> np.ndarray:
        if subtype is not ndarray_token:
            raise UnsafePickleError(f"disallowed ndarray subtype {subtype!r}")
        if not isinstance(base, bytes) or len(base) != 1:
            raise UnsafePickleError("invalid ndarray reconstruct base")
        _checked_array_nbytes(shape, 1, max_array_bytes)
        return _np_reconstruct(np.ndarray, shape, base)

    return _safe_reconstruct


def _make_safe_frombuffer(safe_dtype: Any, max_array_bytes: int):
    def _safe_frombuffer(buf: Any, dtype: Any, shape: Any, order: Any) -> np.ndarray:
        if not isinstance(buf, bytes | bytearray | memoryview):
            raise UnsafePickleError("invalid buffer argument to numpy _frombuffer")
        dt = safe_dtype(dtype)
        nbytes = _checked_array_nbytes(shape, int(dt.itemsize), max_array_bytes)
        if len(buf) < nbytes:
            raise UnsafePickleError("buffer smaller than declared ndarray shape")
        return _np_frombuffer(buf, dt, shape, order)

    return _safe_frombuffer


def _make_safe_scalar(safe_dtype: Any):
    def _safe_scalar(dtype: Any, raw: Any = None) -> Any:
        dt = safe_dtype(dtype)
        if raw is None:
            return _np_scalar(dt)
        if not isinstance(raw, bytes | bytearray):
            raise UnsafePickleError("invalid scalar payload in safe pickle loading")
        return _np_scalar(dt, raw)

    return _safe_scalar


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, stream: io.BytesIO, *, max_array_bytes: int) -> None:
        super().__init__(stream)
        safe_dtype = _make_safe_dtype(max_array_bytes)
        ndarray_token = _make_safe_ndarray_factory(safe_dtype, max_array_bytes)
        reconstruct = _make_safe_reconstruct(ndarray_token, max_array_bytes)
        frombuffer = _make_safe_frombuffer(safe_dtype, max_array_bytes)
        safe_scalar = _make_safe_scalar(safe_dtype)
        self._allowed: dict[tuple[str, str], Any] = {
            ("builtins", "bytearray"): _make_safe_bytes_factory(max_array_bytes, mutable=True),
            ("builtins", "bytes"): _make_safe_bytes_factory(max_array_bytes, mutable=False),
            ("builtins", "complex"): complex,
            ("builtins", "frozenset"): frozenset,
            ("builtins", "set"): set,
            ("builtins", "slice"): slice,
            ("codecs", "encode"): _safe_codecs_encode,
            ("collections", "OrderedDict"): OrderedDict,
            ("numpy", "dtype"): safe_dtype,
            ("numpy", "ndarray"): ndarray_token,
            ("numpy.core.multiarray", "_reconstruct"): reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): reconstruct,
            ("numpy.core.multiarray", "scalar"): safe_scalar,
            ("numpy._core.multiarray", "scalar"): safe_scalar,
            ("numpy.core.numeric", "_frombuffer"): frombuffer,
            ("numpy._core.numeric", "_frombuffer"): frombuffer,
        }

    def find_class(self, module: str, name: str) -> Any:
        target = self._allowed.get((module, name))
        if target is None:
            raise UnsafePickleError(f"disallowed pickle global {module}.{name}")
        return target


def _prescan_pickle_bytes(data: bytes, *, max_opcodes: int) -> None:
    """Inspect opcodes before unpickling; reject forbidden opcodes and missing STOP."""
    saw_stop = False
    op_count = 0
    stream = io.BytesIO(data)
    try:
        for opcode, _arg, _pos in pickletools.genops(stream):
            op_count += 1
            if op_count > max_opcodes:
                raise UnsafePickleError("pickle opcode budget exceeded")
            if opcode.name in _FORBIDDEN_OPCODES:
                raise UnsafePickleError(f"disallowed pickle opcode {opcode.name}")
            if opcode.name == "STOP":
                saw_stop = True
                break
    except UnsafePickleError:
        raise
    except Exception as error:  # noqa: BLE001 - malformed pickle stream
        raise ValueError(f"malformed pickle stream: {error}") from error
    if not saw_stop:
        raise ValueError("pickle stream has no STOP opcode")
    if stream.tell() != len(data):
        raise ValueError("pickle stream has trailing bytes after STOP")


def safe_pickle_loads(
    data: bytes | bytearray | memoryview,
    *,
    max_bytes: int = DEFAULT_MAX_PICKLE_BYTES,
    max_array_bytes: int = DEFAULT_MAX_ARRAY_BYTES,
    max_opcodes: int = DEFAULT_MAX_OPCODES,
) -> Any:
    """Safely unpickle a pure-data Python/NumPy payload from bytes."""
    raw = bytes(data)
    if len(raw) > max_bytes:
        raise UnsafePickleError("pickle payload exceeds safe byte budget")
    _prescan_pickle_bytes(raw, max_opcodes=max_opcodes)
    unpickler = _RestrictedUnpickler(io.BytesIO(raw), max_array_bytes=max_array_bytes)
    try:
        return unpickler.load()
    except UnsafePickleError:
        raise
    except (pickle.UnpicklingError, EOFError, AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"pickle decoding failed: {error}") from error


def safe_pickle_load(
    path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_PICKLE_BYTES,
    max_array_bytes: int = DEFAULT_MAX_ARRAY_BYTES,
    max_opcodes: int = DEFAULT_MAX_OPCODES,
) -> Any:
    """Safely unpickle a pure-data Python/NumPy payload from a file path."""
    target = Path(path)
    size = target.stat().st_size
    if size > max_bytes:
        raise UnsafePickleError("pickle file exceeds safe byte budget")
    return safe_pickle_loads(
        target.read_bytes(),
        max_bytes=max_bytes,
        max_array_bytes=max_array_bytes,
        max_opcodes=max_opcodes,
    )


def all_arrays_finite(value: Any) -> bool:
    """Return True if all nested NumPy numeric arrays and floats are finite."""
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number):
            return bool(np.isfinite(value).all())
        return True
    if isinstance(value, float | np.floating):
        return bool(math.isfinite(float(value)))
    if isinstance(value, dict):
        return all(all_arrays_finite(v) for v in value.values())
    if isinstance(value, list | tuple):
        return all(all_arrays_finite(v) for v in value)
    return True


__all__ = [
    "DEFAULT_MAX_ARRAY_BYTES",
    "DEFAULT_MAX_OPCODES",
    "DEFAULT_MAX_PICKLE_BYTES",
    "UnsafePickleError",
    "all_arrays_finite",
    "safe_pickle_load",
    "safe_pickle_loads",
]
