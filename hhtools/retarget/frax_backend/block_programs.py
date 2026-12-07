# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# ProgramCache, Linux /proc/self/maps budget monitoring, and fixed-block JAX
# programs adapted from EMR (Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
"""Compiled JAX executable budget management and fixed-block execution helpers.

On Linux, XLA CPU JIT executables map thousands of small LLVM memory sections
counted against ``vm.max_map_count`` (default 65,530). :class:`ProgramCache`
evicts the least-recently-used droppable entries whenever ``/proc/self/maps``
reaches ``map_budget`` (falling back to ``max_droppable`` LRU eviction on
macOS/Windows) and invokes ``jax.clear_caches()`` + ``gc.collect()`` so the
underlying ``LoadedExecutable`` handles are actually unmapped.

Top-level imports stay pure Python/NumPy so importing this module never triggers
a JAX import on Python 3.14 or headless machines.
"""

from __future__ import annotations

import gc
import sys
import threading
from collections.abc import Callable, Collection
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_MAX_SDF_PMAP_BYTES",
    "MAP_RESERVE",
    "MapProgram",
    "ProgramCache",
    "RowProgram",
    "ScanProgram",
    "map_count",
    "map_limit",
    "max_pmap_devices_for_sdfs",
]

#: Mappings kept free on Linux for upcoming compilations and the rest of the process.
MAP_RESERVE: int = 20_000
#: Default byte budget for replicating ObjectSDF buffers across multi-device pmap.
DEFAULT_MAX_SDF_PMAP_BYTES: int = 128 * 1024 * 1024


def max_pmap_devices_for_sdfs(
    object_sdfs: Collection[Any],
    *,
    max_total_bytes: int = DEFAULT_MAX_SDF_PMAP_BYTES,
    available_devices: int | None = None,
) -> tuple[int, int]:
    """Compute safe multi-device pmap device cap and total SDF byte footprint.

    Helper for scene batching / multi-device replication: calculates how many
    devices can safely replicate the scene's ``ObjectSDF`` 3-D grids within
    ``max_total_bytes`` (single-clip :class:`FraxScenePipeline` currently runs
    on 1 device and records this budget alongside ``scene_devices_used = 1``).
    Returns ``(max_devices, total_sdf_bytes)``.
    """
    total_bytes = 0
    for sdf in object_sdfs or ():
        vals = getattr(sdf, "values", None)
        if vals is not None:
            total_bytes += int(np.asarray(vals).nbytes)
    if available_devices is None:
        jax_mod = sys.modules.get("jax")
        if jax_mod is not None and hasattr(jax_mod, "local_device_count"):
            try:
                avail = max(1, int(jax_mod.local_device_count()))
            except Exception:
                avail = 1
        else:
            avail = 1
    else:
        avail = max(1, int(available_devices))

    budget = max(1, int(max_total_bytes))
    if total_bytes <= 0:
        return avail, 0
    return max(1, min(avail, budget // total_bytes)), total_bytes


def map_count() -> int | None:
    """Count current process virtual memory mappings on Linux (``None`` elsewhere)."""
    try:
        with open("/proc/self/maps", "rb") as f:
            n = 0
            while chunk := f.read(65536):
                n += chunk.count(b"\n")
            return n
    except OSError:
        return None


def map_limit() -> int | None:
    """Read ``vm.max_map_count`` on Linux (``None`` elsewhere)."""
    try:
        with open("/proc/sys/vm/max_map_count", encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _clear_jax_caches_if_loaded() -> None:
    """Release JAX internal compilation/staging caches if JAX is loaded."""
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None and hasattr(jax_mod, "clear_caches"):
        jax_mod.clear_caches()


class ProgramCache(dict):
    """Thread-safe LRU cache for compiled JAX programs with Linux map-budget protection.

    Call :meth:`make_room` before compiling a new program:

    * On Linux (when :func:`map_count` returns an ``int``), drops the oldest
      third (at least 1) of ``droppable`` entries whenever ``map_count() >= map_budget``
      or ``len(droppable) > max_droppable``.
    * On macOS / Windows (when :func:`map_count` returns ``None``), enforces
      ``len(droppable) <= max_droppable`` via LRU eviction.
    * Whenever at least one entry is evicted, runs ``jax.clear_caches()`` (if
      JAX is loaded) and ``gc.collect()`` so XLA releases ``LoadedExecutable``
      memory mappings.
    """

    def __init__(
        self,
        droppable: Callable[[Any], bool] = lambda _k: True,
        map_budget: int | None = None,
        max_droppable: int = 8,
    ) -> None:
        super().__init__()
        if map_budget is None:
            limit = map_limit()
            map_budget = max((limit if limit is not None else 65_530) - MAP_RESERVE, MAP_RESERVE)
        self.droppable = droppable
        self.map_budget = int(map_budget)
        self.max_droppable = max(1, int(max_droppable))
        self._lock = threading.RLock()
        self._used: dict[Any, int] = {}
        self._clock = 0
        self.dropped = 0

    def __getitem__(self, key: Any) -> Any:
        with self._lock:
            val = super().__getitem__(key)
            self._clock += 1
            self._used[key] = self._clock
            return val

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key in self:
                return self[key]
            return default

    def __setitem__(self, key: Any, value: Any) -> None:
        with self._lock:
            self._clock += 1
            self._used[key] = self._clock
            super().__setitem__(key, value)

    def __delitem__(self, key: Any) -> None:
        with self._lock:
            super().__delitem__(key)
            self._used.pop(key, None)

    def pop(self, key: Any, *args: Any) -> Any:
        with self._lock:
            self._used.pop(key, None)
            return super().pop(key, *args)

    def popitem(self) -> tuple[Any, Any]:
        with self._lock:
            key, val = super().popitem()
            self._used.pop(key, None)
            return key, val

    def setdefault(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key in self:
                return self[key]
            self[key] = default
            return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            for k, v in dict(*args, **kwargs).items():
                self[k] = v

    def __ior__(self, other: Any) -> ProgramCache:
        self.update(other)
        return self

    def clear(self) -> None:
        with self._lock:
            had_entries = len(self) > 0
            super().clear()
            self._used.clear()
        if had_entries:
            _clear_jax_caches_if_loaded()
            gc.collect()

    def make_room(self, *, protect: Collection[Any] = (), reserve: int = 0) -> int:
        """Evict LRU droppable entries if over map budget or ``max_droppable``.

        Pass ``reserve=1`` *before* compiling a new entry so insertion keeps
        ``len(droppable) <= max_droppable``. Keys in ``protect`` are never
        evicted, and Linux map-budget pressure never evicts the last remaining
        entry in this cache.
        """
        protected = set(protect)
        res_n = max(0, int(reserve))
        with self._lock:
            all_droppable = sorted(
                (k for k in list(self.keys()) if self.droppable(k)),
                key=lambda k: self._used.get(k, 0),
            )
            victims = [k for k in all_droppable if k not in protected]
            if not victims:
                return 0
            count = map_count()
            n_over = max(0, len(all_droppable) + res_n - self.max_droppable)
            n_map_drop = 0
            if count is not None and count >= self.map_budget and len(all_droppable) > 1:
                # Over Linux map budget: drop oldest third while preserving >= 1 entry.
                max_evict = len(all_droppable) - 1
                n_map_drop = min(max(len(all_droppable) // 3, 1), max_evict)
            n_drop = min(max(n_over, n_map_drop), len(victims))
            to_drop = victims[:n_drop]

            for k in to_drop:
                super().__delitem__(k)
                self._used.pop(k, None)
            dropped_now = len(to_drop)
            self.dropped += dropped_now

        if dropped_now:
            _clear_jax_caches_if_loaded()
            gc.collect()
        return dropped_now


# ---------------------------------------------------------------------------
# Fixed-block JAX execution wrappers (lazy JAX imports)
# ---------------------------------------------------------------------------


def _rows(tree: Any) -> int:
    import jax

    leaves = jax.tree.leaves(tree)
    if not leaves:
        return 0
    n = len(leaves[0])
    for leaf in leaves[1:]:
        if len(leaf) != n:
            raise ValueError(f"mismatched leading row counts across inputs: {n} vs {len(leaf)}")
    return n


def _block(tree: Any, start: int, size: int) -> Any:
    import jax

    def cut(x: Any) -> np.ndarray:
        s = np.asarray(x)[start : start + size]
        m = len(s)
        if m == size:
            return s
        out = np.empty((size,) + s.shape[1:], dtype=s.dtype)
        out[:m] = s
        out[m:] = s[-1]
        return out

    return jax.tree.map(cut, tree)


def _zeros(block: int, row: Any) -> Any:
    import jax
    import jax.numpy as jnp

    return jax.tree.map(lambda x: jnp.zeros((block,) + tuple(x.shape), x.dtype), row)


def _row_example(row: Any) -> Any:
    import jax
    import jax.numpy as jnp

    def zero(x: Any) -> Any:
        x = x if hasattr(x, "shape") and hasattr(x, "dtype") else np.asarray(x)
        return jnp.zeros(tuple(x.shape), x.dtype)

    return jax.tree.map(zero, row)


def _row(tree: Any, i: Any) -> Any:
    import jax

    return jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, i, 0, keepdims=False), tree)


def _store(bufs: Any, values: Any, i: Any) -> Any:
    import jax
    import jax.numpy as jnp

    return jax.tree.map(
        lambda b, v: jax.lax.dynamic_update_index_in_dim(b, jnp.asarray(v, dtype=b.dtype), i, 0),
        bufs,
        values,
    )


def _join(outs: list[Any], shapes: Any, total: int, counts: list[int] | None = None) -> Any:
    import jax

    if not outs:
        return jax.tree.map(lambda s: np.zeros((0,) + tuple(s.shape), s.dtype), shapes)
    if len(outs) == 1:
        return jax.tree.map(lambda x: np.asarray(x)[:total], outs[0])
    if counts is None:
        return jax.tree.map(lambda *xs: np.concatenate([np.asarray(x) for x in xs])[:total], *outs)
    return jax.tree.map(
        lambda *xs: np.concatenate([np.asarray(x)[:n] for x, n in zip(xs, counts, strict=True)]),
        *outs,
    )


class RowProgram:
    """``fn(*row) -> outputs`` compiled once for vectorised blocks of ``block`` rows."""

    def __init__(self, fn: Callable[..., Any], rows: tuple[Any, ...], block: int = 64) -> None:
        import jax

        self.block = int(block)
        if self.block <= 0:
            raise ValueError(f"block must be >= 1, got {block!r}")
        row = tuple(_row_example(r) for r in rows)
        lowered = jax.jit(jax.vmap(fn)).lower(*_zeros(self.block, row))
        self._shapes = jax.tree.map(
            lambda s: jax.ShapeDtypeStruct(s.shape[1:], s.dtype), lowered.out_info
        )
        self._prog = lowered.compile()

    def __call__(self, *arrays: Any) -> Any:
        total = _rows(arrays)
        outs = [self._prog(*_block(arrays, s, self.block)) for s in range(0, total, self.block)]
        return _join(outs, self._shapes, total)


class MapProgram:
    """``fn(*row, *consts) -> outputs`` compiled as a ``fori_loop`` over fixed blocks."""

    def __init__(
        self,
        fn: Callable[..., Any],
        rows: tuple[Any, ...],
        consts: tuple[Any, ...] = (),
        block: int | tuple[int, ...] = 256,
    ) -> None:
        import jax

        blocks_in = block if isinstance(block, tuple | list) else (block,)
        self.blocks = tuple(sorted({int(b) for b in blocks_in}))
        if not self.blocks or self.blocks[0] <= 0:
            raise ValueError(f"block sizes must be non-empty positive integers, got {block!r}")
        self.block = self.blocks[-1]
        self._row = tuple(_row_example(r) for r in rows)
        self._consts = tuple(consts)
        self._fn = jax.jit(fn, inline=True)
        self._shapes = jax.eval_shape(self._fn, *self._row, *self._consts)
        self._progs: dict[int, Any] = {}
        self._prog_lock = threading.Lock()
        self._n_rows = len(rows)
        if len(self.blocks) == 1:
            self._program(self.block)

    def _program(self, size: int) -> Any:
        import jax
        import jax.numpy as jnp

        prog = self._progs.get(size)
        if prog is not None:
            return prog
        with self._prog_lock:
            prog = self._progs.get(size)
            if prog is None:
                fn, shapes = self._fn, self._shapes

                def run(n, xs, cs):
                    def body(i, bufs):
                        y = fn(*_row(xs, i), *cs)
                        return _store(bufs, y, i)

                    return jax.lax.fori_loop(0, n, body, _zeros(size, shapes))

                prog = (
                    jax.jit(run)
                    .lower(jnp.zeros((), jnp.int32), _zeros(size, self._row), self._consts)
                    .compile()
                )
                self._progs[size] = prog
        return prog

    def _plan(self, total: int) -> list[tuple[int, int, int]]:
        plan: list[tuple[int, int, int]] = []
        start = 0
        while total - start > self.block:
            plan.append((start, self.block, self.block))
            start += self.block
        if total > start:
            size = next(b for b in self.blocks if b >= total - start)
            plan.append((start, total - start, size))
        return plan

    def __call__(self, *args: Any) -> Any:
        arrays, consts = args[: self._n_rows], tuple(args[self._n_rows :])
        total = _rows(arrays)
        plan = self._plan(total)
        outs = [
            self._program(size)(np.int32(n), _block(arrays, start, size), consts)
            for start, n, size in plan
        ]
        return _join(outs, self._shapes, total, [n for _, n, _ in plan])


class ScanProgram:
    """``step(state, row, *consts) -> (state, outputs)`` compiled over fixed blocks."""

    def __init__(
        self,
        step: Callable[..., Any],
        state: Any,
        row: Any,
        consts: tuple[Any, ...] = (),
        block: int = 256,
    ) -> None:
        import jax
        import jax.numpy as jnp

        self.block = int(block)
        if self.block <= 0:
            raise ValueError(f"block must be >= 1, got {block!r}")
        row_ex = _row_example(row)
        state_ex = _row_example(state)
        step_jit = jax.jit(step, inline=True)
        self._shapes = jax.eval_shape(step_jit, state_ex, row_ex, *consts)[1]
        shapes, size = self._shapes, self.block

        def run(st, n, xs, cs):
            def body(i, carry):
                s_cur, bufs = carry
                s_cur, y = step_jit(s_cur, _row(xs, i), *cs)
                return s_cur, _store(bufs, y, i)

            return jax.lax.fori_loop(0, n, body, (st, _zeros(size, shapes)))

        self._prog = (
            jax.jit(run)
            .lower(state_ex, jnp.zeros((), jnp.int32), _zeros(self.block, row_ex), tuple(consts))
            .compile()
        )

    def __call__(self, state: Any, rows: Any, *consts: Any) -> tuple[Any, Any]:
        total = _rows(rows)
        outs = []
        c = tuple(consts)
        for s in range(0, total, self.block):
            n = min(self.block, total - s)
            state, out = self._prog(state, np.int32(n), _block(rows, s, self.block), c)
            outs.append(out)
        return state, _join(outs, self._shapes, total)
