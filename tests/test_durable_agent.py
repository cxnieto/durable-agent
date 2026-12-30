import json
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

from durable_agent import Agent, Diverged, Engine, Journal, LostLease, StepFailed, ToolError, tool
from durable_agent.agent import describe
from durable_agent.cli import main as cli
from durable_agent.journal import SCHEMA

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))
from run_evals import ONCE, World  # noqa: E402


class Crash(BaseException):
    pass


@pytest.fixture
def clock():
    return [1000.0]


@pytest.fixture
def journal(clock):
    j = Journal(":memory:", now=lambda: clock[0])
    yield j
    j.close()


def engine(journal, **options):
    return Engine(journal, lease=10, pause=0, **options)


def crash_at(name, times=1):
    left = [times]

    def fault(point):
        if point == name and left[0]:
            left[0] -= 1
            raise Crash

    return fault


@pytest.mark.parametrize("point", range(1, 41))
def test_a_crash_at_any_point_repeats_nothing(tmp_path, point):
    assert World(tmp_path, (point,)).go() == ONCE


@pytest.mark.parametrize("points", [(a, b, c) for a in (8, 15, 24) for b in (3, 9, 12) for c in (2, 7)])
def test_three_crashes_repeat_nothing(tmp_path, points):
    assert World(tmp_path, points).go() == ONCE


def test_the_test_can_see_a_repetition(tmp_path):
    assert any(World(tmp_path, (p,), "checkpoint").go() != ONCE for p in range(1, 41))


def test_finished_steps_are_read_and_not_done(journal, clock):
    calls = []

    @tool("none")
    def read(n: int) -> int:
        calls.append(n)
        return n * 2

    def code(ctx, given):
        return [ctx.tool(read, {"n": i}) for i in range(3)] + [ctx.now()]

    run = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("before writing the end of the run")).work(run, code)
    clock[0] += 11
    assert engine(journal).work(run, code) == "done"
    assert calls == [0, 1, 2] and json.loads(journal.get(run)["output"])[:3] == [0, 2, 4]


def test_once_without_check_waits_for_a_person(journal, clock):
    done = []

    @tool("once")
    def pay() -> str:
        done.append(1)
        return "paid"

    def code(ctx, given):
        return ctx.tool(pay, {})

    after = "after doing it, before writing it"
    for answer, times in (({"done": True, "result": "seen"}, 1), ({"done": False, "result": None}, 2)):
        done.clear()
        run = journal.create("x")
        with pytest.raises(Crash):
            engine(journal, fault=crash_at(after)).work(run, code)
        clock[0] += 11
        assert engine(journal).work(run, code) == "waiting" and len(done) == 1
        assert engine(journal).work(run, code) == "waiting"
        journal.answer(run, answer)
        assert engine(journal).work(run, code) == "done" and len(done) == times


def test_a_crash_after_saying_it_did_not_happen_asks_again(journal, clock):
    done = []

    @tool("once")
    def pay() -> str:
        done.append(1)
        return "paid"

    def code(ctx, given):
        return ctx.tool(pay, {})

    run = journal.create("x")
    for point in ("before doing it", "after doing it, before writing it"):
        with pytest.raises(Crash):
            engine(journal, fault=crash_at(point)).work(run, code)
        clock[0] += 11
        assert engine(journal).work(run, code) == "waiting"
        journal.answer(run, {"done": len(done) > 0, "result": "paid"})
    assert engine(journal).work(run, code) == "done" and len(done) == 1


def test_an_unexpected_error_in_once_looks_before_trying_again(journal):
    paid = {}

    def look(key):
        return paid.get(key)

    @tool("once", check=look)
    def pay(key: str) -> str:
        paid[key] = "paid"
        raise TimeoutError("the answer was lost")

    run = journal.create("x")
    assert engine(journal).work(run, lambda ctx, _: ctx.tool(pay, {})) == "done"
    assert len(paid) == 1 and journal.steps(run)[0]["tries"] == 1


def test_safe_tools_are_tried_again(journal):
    tries = []

    @tool("none")
    def flaky() -> str:
        tries.append(1)
        if len(tries) < 3:
            raise ConnectionError("no")
        return "ok"

    run = journal.create("x")
    assert engine(journal).work(run, lambda ctx, _: ctx.tool(flaky, {})) == "done" and len(tries) == 3


def test_a_failure_is_also_remembered(journal, clock):
    tries = []

    @tool("once")
    def pay() -> None:
        tries.append(1)
        raise ToolError("the card is not valid")

    def code(ctx, given):
        try:
            ctx.tool(pay, {})
        except StepFailed as e:
            return str(e)

    run = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("after writing it")).work(run, code)
    clock[0] += 11
    engine(journal).work(run, code)
    assert len(tries) == 1 and json.loads(journal.get(run)["output"]) == "the card is not valid"


def test_the_key_is_the_same_in_every_try(journal, clock):
    keys = []

    @tool("keyed")
    def send(key: str) -> None:
        keys.append(key)

    def code(ctx, given):
        ctx.tool(send, {})
        ctx.tool(send, {})

    run = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("after doing it, before writing it")).work(run, code)
    clock[0] += 11
    engine(journal).work(run, code)
    assert keys == [f"{run}-1", f"{run}-1", f"{run}-2"]


def test_changed_code_is_noticed(journal, clock):
    @tool("none")
    def read(n: int) -> int:
        return n

    run = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("after writing it")).work(run, lambda ctx, _: ctx.tool(read, {"n": 1}))
    clock[0] += 11
    with pytest.raises(Diverged, match="step 1 was tool read"):
        engine(journal).work(run, lambda ctx, _: ctx.tool(read, {"n": 2}))


def test_a_run_ends_with_the_code_it_started_with(journal, clock):
    @tool("none")
    def read(n: int) -> int:
        return n

    def old(ctx, _):
        return ctx.tool(read, {"n": 1}) + ctx.tool(read, {"n": 1})

    def new(ctx, _):
        return ctx.tool(read, {"n": 10})

    halfway = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("after writing it")).work(halfway, {"1": old})
    clock[0] += 11
    fresh = journal.create("y")
    assert engine(journal).work_all({"1": old, "2": new}) == {halfway: "done", fresh: "done"}
    assert (journal.get(halfway)["output"], journal.get(fresh)["output"]) == ("2", "10")
    assert (journal.get(halfway)["version"], journal.get(fresh)["version"]) == ("1", "2")


def test_a_worker_without_that_version_leaves_the_run_alone(journal, clock):
    run = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("before writing the end of the run")).work(run, {"1": lambda ctx, _: 1})
    clock[0] += 11
    assert engine(journal).work(run, {"2": lambda ctx, _: 2}) == "running"
    assert journal.get(run)["starts"] == 1
    assert engine(journal).work(run, {"1": lambda ctx, _: 1, "2": lambda ctx, _: 2}) == "done"


def test_a_journal_from_before_versions_uses_the_oldest(journal, clock):
    run = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("before writing the end of the run")).work(run, lambda ctx, _: 0)
    clock[0] += 11
    assert engine(journal).work(run, {"1": lambda ctx, _: 1, "2": lambda ctx, _: 2}) == "done"
    assert journal.get(run)["output"] == "1"


def test_only_one_worker_has_a_run(tmp_path):
    path = tmp_path / "j.db"
    first = Journal(path)
    runs = [first.create("x") for _ in range(30)]
    taken = []

    def take():
        journal = Journal(path)
        taken.extend(r for r in runs if journal.take(r, 60))
        journal.close()

    threads = [threading.Thread(target=take) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(taken) == sorted(runs)
    first.close()


def test_a_worker_that_wakes_up_late_cannot_write(journal, clock):
    def code(ctx, given):
        ctx.now()
        clock[0] += 100
        assert journal.take(ctx.run, 10)
        ctx.now()

    run = journal.create("x")
    with pytest.raises(LostLease):
        engine(journal).work(run, code)
    assert len(journal.steps(run)) == 1


def test_a_slow_step_keeps_its_run(tmp_path):
    journal = Journal(tmp_path / "j.db")
    run = journal.create("x")

    @tool("none")
    def slow() -> None:
        time.sleep(0.8)
        assert journal.pending() == []

    assert Engine(journal, lease=0.3, tries=1).work(run, lambda ctx, _: ctx.tool(slow, {})) == "done"
    journal.close()


@pytest.mark.parametrize("answer", [True, False])
def test_approval(journal, answer):
    done = []

    @tool("once", approval=True)
    def pay(amount: int) -> str:
        done.append(amount)
        return "paid"

    def code(ctx, given):
        try:
            return ctx.tool(pay, {"amount": 5})
        except StepFailed as e:
            return str(e)

    run = journal.create("x")
    assert engine(journal).work(run, code) == "waiting" and not done
    journal.answer(run, answer)
    assert engine(journal).work(run, code) == "done" and done == ([5] if answer else [])


def test_nobody_answers_what_was_not_asked(journal):
    with pytest.raises(ValueError):
        journal.answer(journal.create("x"), True)


def test_creating_twice_with_the_same_id(journal):
    assert journal.create("x", "a") == journal.create("x", "a") == "a"
    with pytest.raises(ValueError):
        journal.create("y", "a")


def test_a_failed_run_says_why(journal):
    def code(ctx, given):
        raise RuntimeError("no idea")

    run = journal.create("x")
    assert engine(journal).work(run, code) == "failed" and "no idea" in journal.get(run)["output"]


def test_tools_have_to_say_what_they_do():
    with pytest.raises(ValueError):
        tool("maybe")
    with pytest.raises(ValueError):
        tool("keyed")(lambda text: None)
    with pytest.raises(ValueError):
        tool("none", check=lambda key: None)


def test_the_model_does_not_see_the_key():
    @tool("keyed")
    def send(to: str, times: int = 1, key: str = "") -> None:
        """Sends
        something."""

    f = describe(send)["function"]
    assert f["description"] == "Sends something." and f["parameters"]["required"] == ["to"]
    assert f["parameters"]["properties"] == {"to": {"type": "string"}, "times": {"type": "integer"}}


def test_mistakes_of_the_model_come_back_as_text(journal):
    @tool("none")
    def read(n: int) -> int:
        return n

    seen = []
    calls = [("nope", "{}"), ("read", "{"), ("read", '{"m": 1}'), ("read", "[1]"), ("read", '{"n": 3}')]

    def model(messages, tools):
        seen.append(messages[-1]["content"])
        if len(seen) > len(calls):
            return {"role": "assistant", "content": "end"}
        name, arguments = calls[len(seen) - 1]
        return {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": name, "arguments": arguments}}]}

    run = journal.create("task")
    assert engine(journal).work(run, Agent(model, [read], "system")) == "done"
    assert [s.startswith("error") for s in seen] == [False, True, True, True, True, False] and seen[-1] == "3"


def test_cli(tmp_path, capsys):
    path = tmp_path / "j.db"
    journal = Journal(path)
    run = journal.create("task")

    def code(ctx, given):
        return "yes!" if ctx.ask("Go on?") else "no"

    Engine(journal).work(run, code)
    assert cli([str(path)]) == 0 and "waiting" in capsys.readouterr().out
    assert cli([str(path), run, "--did-not-happen"]) == 2
    assert cli([str(path), run, "--answer", "yes"]) == 0 and "Go on?" in capsys.readouterr().out
    assert Engine(journal).work_all(code) == {run: "done"}
    assert cli([str(path), "nope"]) == 2 and cli([str(tmp_path / "no.db")]) == 2
    journal.close()


def test_a_run_that_always_kills_its_worker_stops(journal, clock):
    lived = []

    @tool("none")
    def poison() -> str:
        lived.append(1)
        raise Crash

    run, e = journal.create(None), engine(journal, deaths=3)
    for _ in range(3):
        with pytest.raises(Crash):
            e.work(run, lambda ctx, given: ctx.tool(poison, {}))
        clock[0] += 11
    assert e.work(run, lambda ctx, given: ctx.tool(poison, {})) == "failed" and len(lived) == 3
    assert "died 3 times" in journal.get(run)["output"] and run not in journal.pending()


def test_a_finished_step_forgives_the_deaths(journal, clock):
    @tool("none")
    def step(n: int) -> int:
        return n

    run, dies = journal.create(None), [True] * 6

    def code(ctx, given):
        for n in range(6):
            ctx.tool(step, {"n": n})
            if dies[n]:
                dies[n] = False
                raise Crash

    for _ in range(6):
        with pytest.raises(Crash):
            engine(journal, deaths=3).work(run, code)
        clock[0] += 11
    assert engine(journal, deaths=3).work(run, code) == "done"


def test_a_journal_from_before_is_updated(tmp_path):
    old = sqlite3.connect(tmp_path / "old.db")
    old.execute(SCHEMA.split(";")[0].replace(",\n    deaths INTEGER NOT NULL DEFAULT 0", ""))
    old.execute("INSERT INTO runs (id, input, status) VALUES ('a', 'null', 'ready')")
    old.commit()
    old.close()
    j = Journal(tmp_path / "old.db")
    assert j.get("a")["deaths"] == 0
    j.close()


@pytest.mark.parametrize(("failures", "status"), [(2, "done"), (3, "waiting")])
def test_a_check_that_fails_does_not_close_the_run(journal, clock, failures, status):
    paid, looks = {}, []

    def look(key):
        looks.append(key)
        if len(looks) <= failures:
            raise ConnectionError("the bank does not answer")
        return paid.get(key)

    @tool("once", check=look)
    def pay(key: str) -> str:
        paid[key] = "paid"
        return "paid"

    run = journal.create("x")
    with pytest.raises(Crash):
        engine(journal, fault=crash_at("after doing it, before writing it")).work(run, lambda c, _: c.tool(pay, {}))
    clock[0] += 11
    assert engine(journal).work(run, lambda c, _: c.tool(pay, {})) == status
    if status == "waiting":
        journal.answer(run, {"done": True, "result": "seen in the bank"})
        assert engine(journal).work(run, lambda c, _: c.tool(pay, {})) == "done"
    assert len(paid) == 1
