# durable-agent

[![ci](https://github.com/cxnieto/durable-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/cxnieto/durable-agent/actions/workflows/ci.yml)

An agent refunds an order and the computer turns off before it writes down that it did. When it starts again, does it refund twice?

This library makes agents that continue from where they were and do not repeat what they already did. It has no dependencies: the state is in one SQLite file.

![An agent pays a refund and dies before writing it down. The second time it asks the bank and does not pay again](docs/demo.gif)

```python
from durable_agent import Agent, Engine, Journal, tool
from durable_agent.llm import LLM


@tool("none")
def get_order(order_id: int) -> dict:
    """What was bought, how much it cost and who bought it."""
    return shop.order(order_id)


@tool("once", check=lambda key, **_: bank.find(reference=key))
def refund(order_id: int, amount: float, key: str) -> dict:
    """Gives the money back to the customer."""
    return bank.refund(order_id, amount, reference=key)


agent = Agent(LLM(), [get_order, refund], "You solve support tickets.")
journal = Journal("journal.db")
run = journal.create("Order 1042 arrived broken. Refund it.")
print(Engine(journal).work(run, agent))
```

The recording is [`examples/refund.py`](examples/refund.py), which needs no model or key: run it twice.

If the process dies, any other process that calls `Engine(journal).work(run, agent)` continues the same run.

## Results

`python evals/run_evals.py` runs an agent that refunds an order, sends an email and closes a ticket. It has 40 points where it can die: before and after each write, and also between the moment a service does something and the moment its answer arrives. The test kills it at each one, and then at each pair of points.

| | Crashes | Runs that repeated something | Extra refunds | Asked a person |
| --- | ---: | ---: | ---: | ---: |
| Start again | 1 | 26 of 40 | 26 | 0 |
| Save each result when it arrives | 1 | 4 of 40 | 2 | 0 |
| **durable-agent** | 1 | **0 of 40** | 0 | 3 |
| Start again | 2 | 1,404 of 1,600 | 2,080 | 0 |
| Save each result when it arrives | 2 | 248 of 1,600 | 112 | 0 |
| **durable-agent** | 2 | **0 of 1,600** | 0 | 213 |

The test also kills 40 real processes, one at each point, and a new one continues. All 40 finished, nothing was repeated and the final answer was the same.

In these tests the model is a script that always asks for the same tools, so that only the crash changes. The [llm workflow](.github/workflows/llm.yml) repeats the 40 deaths with a real model, qwen2.5 7B: all 40 finished, nothing was repeated and 3 asked a person. In 38 the final answer was word for word the same, because after a crash the model can be asked again and write it another way.

## How it works

**The code runs again from the top.** Every call to the model or to a tool is a numbered step in the journal. After a crash, the finished steps are not done: their result is read. If the code now asks for something different from what the journal has, it stops with an error and does not guess.

**The step that was halfway is the problem.** The journal says that it started, and nobody knows if it ended. What to do depends on what the tool can offer, so each tool has to declare it:

| `effect` | Meaning | After a crash |
| --- | --- | --- |
| `none` | It only reads | Call it again |
| `keyed` | It sends a key, and the service ignores a repeated key | Call it again with the same key |
| `once` with `check` | Repeating it would do it twice, but the service can say if it was done | Ask, and do it only if it was not. If the service does not answer, wait for a person |
| `once` | Repeating it would do it twice and there is no way to know | Stop and ask a person |

The last row is why some runs asked a person. A system that never asks is hiding that it does not know.

The same happens without a crash: if a `once` tool raises an unexpected error, such as a lost connection, the library looks before trying again.

**One owner at a time.** A worker takes a run for 30 seconds and renews it while it is alive. If it goes silent, another one can take it, and from then on the first one can't write in the journal.

**Approvals.** With `approval=True`, the run stops until a person says yes. It can take days, because nothing stays in memory.

**New code, old runs.** Give the versions of your code from the oldest to the newest. New runs start with the last one, and the ones that were halfway finish with the code they started with:

```python
engine.work_all({"1": refund_agent, "2": refund_agent_that_asks_first})
```

When `durable-agent journal.db` shows no unfinished run with version 1, you can delete it. A worker that does not have the version of a run leaves it for one that does.

## Looking at a run

```text
$ durable-agent journal.db ticket-7
ticket-7  done, started 2 times
  asked for  "Ticket 7: Ana says order 1042 arrived broken. Refund it, tell her by…
    1  model  model
       done  1 ms  {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "typ…
    2  tool   get_order {"order_id": 1042}
       done  0 ms  {"order_id": 1042, "item": "ceramic lamp", "paid": 38.5, "email": "an…
    3  model  model
       done  0 ms  {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "typ…
    4  tool   refund {"amount": 38.5, "order_id": 1042}
       done  104 ms  {"refunded": 38.5, "order_id": 1042}
```

Here the process died in step 4, with the refund already done. The second one asked the bank, found it and went on.

When a run waits for a person, the same command answers it: `--answer yes`, `--happened '{"closed": true}'` or `--did-not-happen`.

## Limits

- "Exactly once" does not exist without help from the other side. `check` and `keyed` are only as good as the service behind them. If a request is still travelling when `check` asks, the answer is no and it can happen twice.
- The code between steps has to do the same every time. For the time there is `ctx.now()`. Anything random goes inside a tool.
- If you change the code while a run is halfway and give it no version, that run can stop with `Diverged`.
- If the model does not answer after three tries, the run ends as failed. It does not start again by itself.
- A run whose worker dies ten times in a row without finishing a step ends as failed, so that one bad input can't repeat forever. Change it with `Engine(journal, deaths=...)`.
- The tests kill processes, not the power supply. SQLite is set to wait until each write is on the disk, but that has not been tested here.
- For production there are complete systems such as [Temporal](https://temporal.io) and [DBOS](https://www.dbos.dev). This one shows the idea in about 400 lines.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
python evals/run_evals.py
```

MIT License
