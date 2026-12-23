"""A run that stands still with the GIL held: every stack is printed and the command starts again, the third time it ends with code 1."""
import os
import subprocess
import sys

import pytest

from train import ROOT
from train.experts import LIBRARY

CODE = """
import ctypes, faulthandler, signal, sys
from train.experts import _library, LIBRARY
faulthandler.register(signal.SIGUSR1, all_threads=True)
print("run", flush=True)
lib = _library(LIBRARY)
lib.bt_guard(0.6)
lib.bt_beat(1)
lib.bt_beat(0)
ctypes.PyDLL(None).usleep(900000)       # nothing runs: a long wait is none of the guard's business
lib.bt_beat(1)
def hold(): ctypes.PyDLL(None).sleep(60)
hold()
"""


@pytest.mark.skipif(not LIBRARY.exists(), reason=f"{LIBRARY} is not built")
def test_a_standing_run_starts_again():
    env = {k: v for k, v in os.environ.items() if k != "BASALT_TRAIN_STALLS"}
    done = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, env=env, timeout=50, capture_output=True, text=True)
    assert done.returncode == 1, done.stderr[-2000:]
    assert done.stdout.count("run\n") == 3
    assert done.stderr.count("in hold") == 3 and "libbasalt_train.so" in done.stderr      # the Python stacks, and the native ones
    assert "the run stood still 3 times" in done.stderr
