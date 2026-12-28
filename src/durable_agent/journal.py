"""What each run has done so far, in SQLite. A step is written before it starts and again when it ends."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, input TEXT NOT NULL, status TEXT NOT NULL, output TEXT,
    owner TEXT, until REAL NOT NULL DEFAULT 0, starts INTEGER NOT NULL DEFAULT 0, created REAL, updated REAL,
    deaths INTEGER NOT NULL DEFAULT 0, version TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    run TEXT, seq INTEGER, kind TEXT, name TEXT, input TEXT, status TEXT, output TEXT,
    tries INTEGER NOT NULL DEFAULT 1, started REAL, finished REAL, PRIMARY KEY (run, seq)
);
"""


class LostLease(Exception):
    """Another worker has the run now, so this one can't write anything else."""


class Journal:
    def __init__(self, path: str | Path, now: Callable[[], float] = time.time):
        self.now = now
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = FULL")
        self._db.executescript(SCHEMA)
        columns = {c["name"] for c in self._db.execute("PRAGMA table_info(runs)")}
        for name, kind in (("deaths", "INTEGER NOT NULL DEFAULT 0"), ("version", "TEXT")):
            if name not in columns:
                self._db.execute(f"ALTER TABLE runs ADD COLUMN {name} {kind}")
        self._lock = threading.Lock()

    def _run(self, sql: str, **values) -> int:
        with self._lock:
            return self._db.execute(sql, values).rowcount

    def _rows(self, sql: str, **values) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, values)]

    def create(self, given: object, run: str | None = None) -> str:
        """Asking twice with the same id is the same run, so whoever creates it can also be retried."""
        run = run or uuid.uuid4().hex[:12]
        self._run(
            "INSERT INTO runs (id, input, status, created, updated) VALUES (:run, :input, 'ready', :now, :now) "
            "ON CONFLICT DO NOTHING",
            run=run,
            input=json.dumps(given),
            now=self.now(),
        )
        if self.get(run)["input"] != json.dumps(given):
            raise ValueError(f"the run {run} already exists with another input")
        return run

    def get(self, run: str) -> dict:
        rows = self._rows("SELECT * FROM runs WHERE id = :run", run=run)
        if not rows:
            raise KeyError(f"there is no run {run}")
        return rows[0]

    def runs(self) -> list[dict]:
        return self._rows("SELECT * FROM runs ORDER BY created DESC")

    def steps(self, run: str) -> list[dict]:
        return self._rows("SELECT * FROM steps WHERE run = :run ORDER BY seq", run=run)

    def pending(self) -> list[str]:
        """New runs, and those whose worker stopped giving signs of life."""
        rows = self._rows(
            "SELECT id FROM runs WHERE status = 'ready' OR (status = 'running' AND until < :now) ORDER BY created",
            now=self.now(),
        )
        return [r["id"] for r in rows]

    def take(self, run: str, seconds: float) -> str | None:
        """Makes this worker the owner, or returns None if the run has one that is alive or there is nothing to do."""
        owner = uuid.uuid4().hex
        done = self._run(
            "UPDATE runs SET status = 'running', owner = :owner, until = :until, starts = starts + 1, updated = :now, "
            "deaths = deaths + (status = 'running') "
            "WHERE id = :run AND (status = 'ready' OR (status = 'running' AND until < :now))",
            run=run,
            owner=owner,
            until=self.now() + seconds,
            now=self.now(),
        )
        return owner if done else None

    def pin(self, run: str, owner: str, version: str) -> None:
        """The version of the code that a run starts with is the one it ends with."""
        self._mine(
            "UPDATE runs SET version = COALESCE(version, :version) WHERE id = :run AND owner = :owner",
            run,
            owner,
            version=version,
        )

    def renew(self, run: str, owner: str, seconds: float) -> None:
        self._mine("UPDATE runs SET until = :until WHERE id = :run AND owner = :owner", run, owner, until=seconds)

    def _mine(self, sql: str, run: str, owner: str, until: float | None = None, **values) -> None:
        if until is not None:
            values["until"] = self.now() + until
        if not self._run(sql, run=run, owner=owner, **values):
            raise LostLease(run)

    def close_run(self, run: str, owner: str, status: str, output: object = None) -> None:
        self._mine(
            "UPDATE runs SET status = :status, output = :output, owner = NULL, until = 0, updated = :now "
            "WHERE id = :run AND owner = :owner",
            run,
            owner,
            status=status,
            output=json.dumps(output),
            now=self.now(),
        )

    def begin(self, run: str, owner: str, seq: int, kind: str, name: str, given: str) -> None:
        self._mine(
            "INSERT INTO steps (run, seq, kind, name, input, status, started) "
            "SELECT :run, :seq, :kind, :name, :input, 'started', :now "
            "WHERE EXISTS (SELECT 1 FROM runs WHERE id = :run AND owner = :owner) "
            "ON CONFLICT DO UPDATE SET tries = tries + 1, status = 'started'",
            run,
            owner,
            seq=seq,
            kind=kind,
            name=name,
            input=given,
            now=self.now(),
        )

    def end(self, run: str, owner: str, seq: int, status: str, output: object) -> None:
        self._mine(
            "UPDATE steps SET status = :status, output = :output, finished = :now WHERE run = :run AND seq = :seq "
            "AND EXISTS (SELECT 1 FROM runs WHERE id = :run AND owner = :owner)",
            run,
            owner,
            seq=seq,
            status=status,
            output=json.dumps(output),
            now=self.now(),
        )
        self._run("UPDATE runs SET deaths = 0 WHERE id = :run AND deaths > 0", run=run)

    def answer(self, run: str, output: object) -> None:
        """A person answers the question that has the run waiting."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute("SELECT status FROM runs WHERE id = ?", (run,)).fetchone()
                if row is None or row["status"] != "waiting":
                    raise ValueError(f"the run {run} is not waiting for an answer")
                self._db.execute(
                    "UPDATE steps SET status = 'answered', output = ?, finished = ? WHERE run = ? AND status = 'asked'",
                    (json.dumps(output), self.now(), run),
                )
                self._db.execute("UPDATE runs SET status = 'ready', updated = ? WHERE id = ?", (self.now(), run))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._db.close()
