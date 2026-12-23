"""Kills an agent at every point of its work and looks at what it did: python evals/run_evals.py [--llm]"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from shop import TASK, Shop, scripted, support

from durable_agent import Engine, Journal

ONCE = {"refunds": 1, "emails": 1, "notes": 1}
ROOT = Path(__file__).parent


class Crash(BaseException):
    pass


class World:
    """One run with its journal and its shop. `die` has the points where it crashes, one for each start."""

    def __init__(self, folder: Path, die: tuple[int, ...] = (), way: str = "durable"):
        self.clock = [1000.0]
        self.journal = Journal(":memory:", now=lambda: self.clock[0])
        self.shop = Shop(":memory:", self.fault)
        self.die, self.way, self.seen, self.points, self.asked = list(die), way, 0, [], 0

    def fault(self, point: str) -> None:
        self.seen += 1
        self.points.append(point)
        if self.die and self.seen == self.die[0]:
            self.die.pop(0)
            raise Crash

    def go(self) -> dict[str, int]:
        tools = self.shop.tools()
        if self.way != "durable":
            tools = [replace(t, effect="none", check=None) for t in tools]
        engine = Engine(self.journal, lease=10, fault=self.fault)
        run = self.journal.create(TASK)
        for _ in range(20):
            self.seen = 0
            self.clock[0] += 100
            try:
                status = engine.work(run, support(self.shop, scripted, tools))
            except Crash:
                if self.way == "restart":
                    run = self.journal.create(TASK)
                continue
            if status == "waiting":
                self.asked += 1
                happened = self.shop.done()["notes"] > 0
                self.journal.answer(run, {"done": happened, "result": {"closed": True} if happened else None})
                continue
            if status != "done":
                raise RuntimeError(self.journal.get(run)["output"])
            break
        self.journal.close()
        return self.shop.done()


def simulated(folder: Path) -> tuple[list[str], bool]:
    clean = World(folder)
    clean.go()
    n = len(clean.points)
    out = [
        f"The work has {n} points where it can die.\n",
        "| | Crashes | Runs that repeated something | Extra refunds | Extra emails | Extra notes | Asked a person |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    names = {
        "restart": "Start again",
        "checkpoint": "Save each result when it arrives",
        "durable": "durable-agent",
    }
    ok = True
    for crashes, cases in (
        (1, [(i,) for i in range(1, n + 1)]),
        (2, list(itertools.product(range(1, n + 1), repeat=2))),
    ):
        for way, name in names.items():
            extra, repeated, asked, missing = Counter(), 0, 0, 0
            for die in cases:
                world = World(folder, die, way)
                done = world.go()
                over = {k: done[k] - 1 for k in ONCE}
                missing += any(v < 0 for v in over.values())
                repeated += any(v > 0 for v in over.values())
                asked += world.asked > 0
                extra.update(over)
            cells = " | ".join(str(extra[k]) for k in ONCE)
            out.append(f"| {name} | {crashes} | {repeated} of {len(cases)} | {cells} | {asked} |")
            ok &= not missing and (way != "durable" or not repeated)
    return out, ok


def killed(folder: Path, llm: bool) -> tuple[list[str], bool]:
    """The same with real processes: another process takes the run where the dead one left it."""

    def work(place: Path, run: str, die: int) -> tuple[int, str]:
        command = [sys.executable, str(ROOT / "worker.py"), str(place), run, str(die), *(["--llm"] if llm else [])]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode not in (0, 9):
            raise RuntimeError(done.stderr)
        return done.returncode, done.stdout.strip()

    def fresh(name: str) -> tuple[Path, str]:
        place = folder / name
        place.mkdir()
        journal = Journal(place / "journal.db")
        run = journal.create(TASK)
        journal.close()
        return place, run

    place, run = fresh("clean")
    _, said = work(place, run, 0)
    points = int(said.split()[1])
    base = Shop(place / "shop.db").done()
    repeated = finished = asked = same = 0
    first = Journal(place / "journal.db").get(run)["output"]
    for die in range(1, points + 1):
        place, run = fresh(f"die-{die}")
        code, said = work(place, run, die)
        if code == 9:
            time.sleep(31 if llm else 0.02)
            code, said = work(place, run, 0)
        shop, journal = Shop(place / "shop.db"), Journal(place / "journal.db")
        while journal.get(run)["status"] == "waiting":
            asked += 1
            happened = shop.done()["notes"] > 0
            journal.answer(run, {"done": happened, "result": {"closed": True} if happened else None})
            work(place, run, 0)
        finished += journal.get(run)["status"] == "done"
        same += journal.get(run)["output"] == first
        repeated += any(v > max(1, base[k]) for k, v in shop.done().items())
        shop.db.close()
        journal.close()
    out = [
        f"{points} processes killed, one at each point, and another one continues:",
        f"{finished} finished, {repeated} repeated something and {asked} asked a person.",
        f"{same} gave the same final answer as the one that nobody killed.",
        f"Without a crash the agent does {json.dumps(base)}.",
    ]
    return out, finished == points and not repeated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="use a real model, set in DURABLE_AGENT_LLM")
    ns = parser.parse_args()
    ok = True
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        if not ns.llm:
            lines, ok = simulated(Path(folder))
            print("\n".join(lines) + "\n")
        lines, good = killed(Path(folder), ns.llm)
        print("\n".join(lines))
    return 0 if ok and good else 1


if __name__ == "__main__":
    raise SystemExit(main())
