"""Thread-safe logging and terminal restore for parallel inference."""

import os
import queue
import sys

log_queue = queue.Queue()


def log_worker():
    while True:
        message = log_queue.get()
        if message is None:
            break
        print(message, flush=True)


def log(message):
    log_queue.put(message)


def restore_terminal():
    sys.stdout.flush()
    if not sys.stdin.isatty():
        sys.stdin = open("/dev/tty", "r")
    os.system("stty sane")
