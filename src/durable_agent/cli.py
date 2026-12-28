"""durable-agent journal.db [run] [--answer yes|no | --happened JSON | --did-not-happen]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .journal import Journal


def cut(text: str, size: int = 70) -> str:
    return text if len(text) <= size else text[: size - 1] + "…"


def show(journal: Journal, run: str) -> None:
    r = journal.get(run)
    print(
        f"{r['id']}  {r['status']}, started {r['starts']} time{'s' if r['starts'] != 1 else ''}"
        + (f", code {r['version']}" if r["version"] else "")
    )
    print(f"  asked for  {cut(r['input'])}")
    for s in journal.steps(run):
        took = "" if s["finished"] is None else f"{(s['finished'] - s['started']) * 1000:.0f} ms"
        again = f", tried {s['tries']} times" if s["tries"] > 1 else ""
        given = "" if s["kind"] == "model" else cut(s["input"], 60)
        print(f"  {s['seq']:>3}  {s['kind']:6} {s['name']} {given}".rstrip())
        print(f"       {s['status']}{again}  {took}  {cut(s['output'] or '')}")
    if r["output"] not in (None, "null"):
        print(f"  result  {cut(r['output'], 200)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="durable-agent", description="Look at the runs and answer their questions.")
    parser.add_argument("journal")
    parser.add_argument("run", nargs="?")
    answer = parser.add_mutually_exclusive_group()
    answer.add_argument("--answer", choices=["yes", "no"], help="answer a question or an approval")
    answer.add_argument("--happened", metavar="JSON", help="the step in doubt was done, and this was its result")
    answer.add_argument("--did-not-happen", action="store_true", help="the step in doubt was not done, so do it")
    ns = parser.parse_args(argv)
    if not Path(ns.journal).is_file():
        print(f"there is no journal at {ns.journal}", file=sys.stderr)
        return 2
    journal = Journal(ns.journal)
    try:
        if ns.run is None:
            for r in journal.runs():
                print(f"{r['id']}  {r['status']:8} {cut(r['input'])}")
            return 0
        asked = next((s for s in journal.steps(ns.run) if s["status"] == "asked"), None)
        if ns.answer or ns.happened is not None or ns.did_not_happen:
            if asked is None or bool(ns.answer) != (asked["kind"] == "person"):
                print("the run is not waiting for that", file=sys.stderr)
                return 2
            done = {"done": ns.happened is not None, "result": json.loads(ns.happened) if ns.happened else None}
            journal.answer(ns.run, ns.answer == "yes" if ns.answer else done)
        show(journal, ns.run)
    except (KeyError, ValueError) as e:
        print(e.args[0] if e.args else e, file=sys.stderr)
        return 2
    finally:
        journal.close()
    return 0
