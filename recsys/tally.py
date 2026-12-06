"""Counts that many threads add to at once, for /health (answers, cache hits, admissions, searches).

A plain dict's `counts[k] += 1` is three steps (read, add 1, write back), and a front desk answers up to 64
requests at once in threads: two can both read 5 and both write 6, losing a count. Tally.add holds a lock
for the three steps. Reading needs none: a Tally is a dict, compared and shown as one.
"""
import threading


class Tally(dict):
    def __init__(self, *names):
        super().__init__(dict.fromkeys(names, 0))
        self.lock = threading.Lock()

    def add(self, name, n=1):
        with self.lock:
            self[name] += n
