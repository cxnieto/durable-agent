"""Runs a function step by step. After a crash it runs it again from the top, and the finished steps are not done:
their result is read from the journal. The only step that needs care is the one that was halfway."""

from __future__ import annotations

import hashlib
import inspect
import json
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .journal import Journal, LostLease

EFFECTS = ("none", "keyed", "once")


class ToolError(Exception):
    """The tool did nothing, and this is why. The model gets the message."""


class StepFailed(Exception):
    pass


class Diverged(Exception):
    """The code does not ask for the same steps as before, so what the journal has is not for it."""


class Waiting(Exception):
    pass


@dataclass(frozen=True)
class Tool:
    """
    effect says what happens if the tool is called twice:
      none   it only reads, so calling it again is harmless
      keyed  it takes a `key`, and whoever receives it ignores the same key twice
      once   calling it again would do it again. `check(key, **arguments)` says if it was done: it returns the result,
             or None. Without `check`, a person decides.
    """

    run: Callable[..., Any]
    effect: str
    check: Callable[..., Any] | None = None
    approval: bool = False

    @property
    def name(self) -> str:
        return self.run.__name__

    @property
    def parameters(self) -> list[inspect.Parameter]:
        return [p for p in inspect.signature(self.run).parameters.values() if p.name != "key"]


def tool(effect: str, check: Callable[..., Any] | None = None, approval: bool = False) -> Callable[..., Tool]:
    if effect not in EFFECTS:
        raise ValueError(f"effect has to be one of {', '.join(EFFECTS)}")
    if check and effect != "once":
        raise ValueError("check is only for tools with effect once")

    def wrap(run: Callable[..., Any]) -> Tool:
        if effect == "keyed" and "key" not in inspect.signature(run).parameters:
            raise ValueError(f"{run.__name__} needs a parameter called key")
        return Tool(run, effect, check, approval)

    return wrap


class Context:
    def __init__(self, engine: Engine, run: str, owner: str):
        self._engine, self._journal, self.run, self._owner = engine, engine.journal, run, owner
        self._done = {s["seq"]: s for s in self._journal.steps(run)}
        self._seq = 0

    def model(self, call: Callable[[], Any], given: object) -> Any:
        """Asking the model again costs money but breaks nothing. Its input is kept as a hash, because it is long."""
        digest = hashlib.sha256(json.dumps(given, sort_keys=True).encode()).hexdigest()
        return self._step("model", "model", digest, lambda _: call(), "none")

    def tool(self, tool: Tool, arguments: dict) -> Any:
        if tool.approval and not self.ask(f"Run {tool.name} with {json.dumps(arguments, ensure_ascii=False)}?"):
            raise StepFailed("a person did not allow it")

        def run(key: str) -> Any:
            return tool.run(**arguments, **({"key": key} if takes_key(tool.run) else {}))

        def check(key: str) -> Any:
            return tool.check(**arguments, key=key)

        given = json.dumps(arguments, sort_keys=True)
        return self._step("tool", tool.name, given, run, tool.effect, check if tool.check else None)

    def ask(self, question: str) -> Any:
        """Stops the run until a person answers. It can take days: nothing stays in memory."""
        seq, old = self._next("person", "ask", question)
        if old and old["status"] == "answered":
            return json.loads(old["output"])
        self._wait(seq, "person", "ask", question)

    def now(self) -> float:
        return self._step("value", "now", "", lambda _: time.time(), "none")

    def _next(self, kind: str, name: str, given: str) -> tuple[int, dict | None]:
        self._seq += 1
        old = self._done.get(self._seq)
        if old and (old["kind"], old["name"], old["input"]) != (kind, name, given):
            was = f"{old['kind']} {old['name']}({old['input']})"
            raise Diverged(f"step {self._seq} was {was} and now it is {kind} {name}({given})")
        return self._seq, old

    def _wait(self, seq: int, kind: str, name: str, given: str) -> None:
        self._journal.begin(self.run, self._owner, seq, kind, name, given)
        self._journal.end(self.run, self._owner, seq, "asked", None)
        raise Waiting

    def _step(self, kind: str, name: str, given: str, run, effect: str, check=None) -> Any:
        seq, old = self._next(kind, name, given)
        fault, key = self._engine.fault, f"{self.run}-{seq}"
        if old and old["status"] == "done":
            return json.loads(old["output"])
        if old and old["status"] == "failed":
            raise StepFailed(json.loads(old["output"]))
        if old and old["status"] == "asked":
            raise Waiting
        if old and old["status"] == "answered":
            answer = json.loads(old["output"])
            if answer["done"]:
                return self._finish(seq, "done", answer["result"])
        elif old and effect == "once":
            found = self._recover(seq, kind, name, given, key, check)
            if found is not None:
                return self._finish(seq, "done", found)
        for attempt in range(self._engine.tries):
            fault("before writing that it starts")
            self._journal.begin(self.run, self._owner, seq, kind, name, given)
            fault("before doing it")
            try:
                result = run(key)
            except ToolError as e:
                return self._finish(seq, "failed", str(e))
            except Exception as e:
                if effect == "once":
                    found = self._recover(seq, kind, name, given, key, check)
                    if found is not None:
                        return self._finish(seq, "done", found)
                if attempt + 1 == self._engine.tries:
                    return self._finish(seq, "failed", f"{type(e).__name__}: {e}")
                time.sleep(self._engine.pause * 2**attempt)
                continue
            fault("after doing it, before writing it")
            return self._finish(seq, "done", result)

    def _recover(self, seq: int, kind: str, name: str, given: str, key: str, check) -> Any:
        """It started and nobody knows if it ended. Ask whoever received it, and if that is not possible, a person."""
        for attempt in range(self._engine.tries if check else 0):
            try:
                return check(key)
            except Exception:
                if attempt + 1 < self._engine.tries:
                    time.sleep(self._engine.pause * 2**attempt)
        self._wait(seq, kind, name, given)

    def _finish(self, seq: int, status: str, output: Any) -> Any:
        self._journal.end(self.run, self._owner, seq, status, output)
        self._engine.fault("after writing it")
        if status == "failed":
            raise StepFailed(output)
        return json.loads(json.dumps(output))


def takes_key(run: Callable[..., Any]) -> bool:
    return "key" in inspect.signature(run).parameters


class Engine:
    def __init__(
        self,
        journal: Journal,
        lease: float = 30.0,
        tries: int = 3,
        pause: float = 0.5,
        fault: Callable[[str], None] = lambda point: None,
        deaths: int = 10,
    ):
        self.journal, self.lease, self.tries, self.pause, self.fault = journal, lease, tries, pause, fault
        self.deaths = deaths

    def work(self, run: str, code: Callable[[Context, Any], Any] | dict[str, Callable[[Context, Any], Any]]) -> str:
        """Moves a run forward until it ends or has to wait. Returns its status.

        With several versions of the code, from the oldest to the newest, a new run gets the last one and keeps it:
        the runs that were halfway when you changed the code finish with the code they started with.
        """
        if isinstance(code, dict):
            row = self.journal.get(run)
            version = row["version"] or (next(iter(code)) if row["starts"] else list(code)[-1])
            if version not in code:  # a worker that still has that version will do it
                return row["status"]
            code = code[version]
        else:
            version = None
        owner = self.journal.take(run, self.lease)
        if owner is None:
            return self.journal.get(run)["status"]
        if version is not None:
            self.journal.pin(run, owner, version)
        if (died := self.journal.get(run)["deaths"]) >= self.deaths:
            self.journal.close_run(
                run, owner, "failed", f"the worker died {died} times in a row without finishing a step"
            )
            return "failed"
        with self._alive(run, owner):
            try:
                output = code(Context(self, run, owner), json.loads(self.journal.get(run)["input"]))
            except Waiting:
                self.journal.close_run(run, owner, "waiting")
            except (LostLease, Diverged):
                raise
            except Exception as e:
                self.journal.close_run(run, owner, "failed", f"{type(e).__name__}: {e}")
            else:
                self.fault("before writing the end of the run")
                self.journal.close_run(run, owner, "done", output)
        return self.journal.get(run)["status"]

    def work_all(
        self, code: Callable[[Context, Any], Any] | dict[str, Callable[[Context, Any], Any]]
    ) -> dict[str, str]:
        return {run: self.work(run, code) for run in self.journal.pending()}

    @contextmanager
    def _alive(self, run: str, owner: str):
        """Keeps the run while a slow step is running."""
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(self.lease / 3):
                try:
                    self.journal.renew(run, owner, self.lease)
                except LostLease:
                    return

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
