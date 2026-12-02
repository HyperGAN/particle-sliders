"""Replay historical pytest cases sequentially with shared, read-only CPU imports.

Each input line is a JSON object with cwd, environment, pytest arguments and log.
A new child executes one case, writes its log and exits before the next case.
Use a separate parent for each pinned environment. The receipts also give the
standalone pytest command, which runs the same test without this startup shortcut.
"""

import json
import os
import signal
import sys

import numpy
import particlegan
import pytest
import torch


def run(case):
    pid = os.fork()
    if pid:
        _, status = os.waitpid(pid, 0)
        return os.waitstatus_to_exitcode(status)
    try:
        signal.alarm(1800)
        os.chdir(case["cwd"])
        os.environ.update(case["env"])
        if observer := os.environ.get("PYTHONPATH"):
            sys.path.insert(0, observer)
        with open(case["log"], "w") as output:
            os.dup2(output.fileno(), 1)
            os.dup2(output.fileno(), 2)
            try:
                status = int(pytest.main(case["args"]))
            except BaseException:
                import traceback
                traceback.print_exc()
                status = 3
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(status)
    except BaseException:
        os._exit(3)


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
    for request in sys.stdin:
        print(run(json.loads(request)), flush=True)
