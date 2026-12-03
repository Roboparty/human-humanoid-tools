"""Shared SQLite WAL and transactional schema-initialization helpers."""

from __future__ import annotations

import contextlib
import random
import sqlite3
import time
from collections.abc import Callable


def initialize_sqlite_wal(
    connect: Callable[[], sqlite3.Connection],
    setup: Callable[[sqlite3.Connection], None],
    *,
    max_attempts: int = 20,
) -> None:
    """Enable WAL mode and run transactional DDL safely under cold-start races.

    When multiple runtimes open a brand-new SQLite database at the same moment,
    concurrent ``PRAGMA journal_mode=WAL`` calls can hit an immediate rollback-
    to-WAL upgrade deadlock (``database is locked``) even with a long
    ``busy_timeout``.  Closing the connection and retrying after a short
    jittered backoff breaks lockstep and guarantees every store finishes
    initialization cleanly.
    """

    for attempt in range(max_attempts):
        try:
            with contextlib.closing(connect()) as connection, connection:
                mode_row = connection.execute("PRAGMA journal_mode").fetchone()
                mode = str(mode_row[0]).lower() if mode_row is not None else ""
                if mode not in {"wal", "memory"}:
                    updated_row = connection.execute("PRAGMA journal_mode=WAL").fetchone()
                    mode = str(updated_row[0]).lower() if updated_row is not None else ""
                if mode not in {"wal", "memory"}:
                    if attempt < min(max_attempts - 1, 4):
                        raise sqlite3.OperationalError(
                            f"database is busy switching to WAL mode (got {mode!r})"
                        )
                    raise sqlite3.OperationalError(
                        f"failed to enable SQLite WAL journal mode (got {mode!r})"
                    )
                connection.execute("BEGIN IMMEDIATE")
                setup(connection)
            return
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if ("locked" not in message and "busy" not in message) or attempt == max_attempts - 1:
                raise
            time.sleep(min(0.02 * (attempt + 1), 0.2) + random.uniform(0.0, 0.03))


__all__ = ["initialize_sqlite_wal"]
