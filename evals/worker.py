"""A process that works on one run and dies at the point it is told: worker.py folder run point [--llm]"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from shop import Shop, scripted, support

from durable_agent import Engine, Journal
from durable_agent.llm import LLM


def main() -> int:
    folder, run, die = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    seen = [0]

    def fault(point: str) -> None:
        seen[0] += 1
        if seen[0] == die:
            os._exit(9)

    journal = Journal(folder / "journal.db")
    shop = Shop(folder / "shop.db", fault)
    model = LLM() if "--llm" in sys.argv else scripted
    status = Engine(journal, lease=0.01 if model is scripted else 30, fault=fault, pause=0).work(
        run, support(shop, model)
    )
    print(status, seen[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
