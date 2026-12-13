"""Logging, timing and peak-memory measurement shared by the scripts."""
import json
import logging
import os
import platform
import sys
import threading
import time
from datetime import datetime, timezone

import psutil

from config import RESULTS


def get_logger(name):
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(name)s | %(message)s")
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(RESULTS / "run_log.txt")):
            h.setFormatter(fmt)
            log.addHandler(h)
    return log


class PeakMemory:
    """Samples system memory in use and reports the peak increase over the level at start.

    This covers this Python process and the Spark JVM it launches, without double-counting
    shared pages the way summing per-process RSS would."""

    def __init__(self, interval=0.2):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, psutil.virtual_memory().used - self.base)
            time.sleep(self.interval)

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.base = psutil.virtual_memory().used
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
        self._stop.set()
        self._th.join()
        self.peak_gb = self.peak / 1e9


def environment():
    import importlib
    libs = {}
    for m in ("pyspark", "pandas", "numpy", "sklearn", "xgboost", "shap", "fairlearn", "streamlit", "plotly"):
        try:
            libs[m] = importlib.import_module(m).__version__
        except Exception:
            pass
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": platform.platform(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "libraries": libs}


def save_json(obj, name):
    with open(RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return json.load(f)
