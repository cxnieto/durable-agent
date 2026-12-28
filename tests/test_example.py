import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_the_example_pays_once_although_it_dies(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    command = [sys.executable, str(ROOT / "examples" / "refund.py")]
    first = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    time.sleep(1.2)
    second = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert first.returncode == 9 and "paid 38.5" in first.stdout
    assert second.returncode == 0 and "refunds in the bank: 1" in second.stdout, second.stderr
