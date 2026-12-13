"""Scalability benchmark: pandas (one core) vs. Spark local[1|2|4] on 25%, 50%, 100% and 200% of the click log.

Each measurement is a fresh process (scale_job.py); every configuration is repeated REPEATS times
and the mean is reported. Writes results/scalability.json, scalability.csv and fig_scalability.png.
"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS, ROOT
from utils import environment, get_logger, save_json

log = get_logger("scalability")
REPEATS = 2
FRACTIONS = [0.25, 0.5, 1.0, 2.0]
CONFIGS = [("pandas", 1), ("spark", 1), ("spark", 2), ("spark", 4)]


def one(engine, workers, frac):
    cmd = [sys.executable, str(ROOT / "src" / "scale_job.py"), "--engine", engine, "--workers", str(workers), "--fraction", str(frac)]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "src", env={**os.environ, "PYTHONWARNINGS": "ignore"})
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
    if not line:  # e.g. killed for running out of memory
        return {"engine": engine, "workers": workers, "fraction": frac, "failed": True,
                "error": (out.stderr.strip().splitlines() or ["killed (exit %d)" % out.returncode])[-1][:300]}
    r = json.loads(line[0][7:]); r["failed"] = False
    return r


def main():
    rows = []
    for frac in FRACTIONS:
        for engine, w in CONFIGS:
            for r in range(REPEATS):
                res = one(engine, w, frac)
                res["repeat"] = r
                rows.append(res)
                if res["failed"]:
                    log.info("%s w=%d frac=%.2f FAILED: %s", engine, w, frac, res["error"])
                else:
                    log.info("%s w=%d frac=%.2f job=%.1fs startup=%.1fs mem=%.2fGB", engine, w, frac,
                             res["job_seconds"], res["startup_seconds"], res["peak_memory_gb"])
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "scalability.csv", index=False)
    summarise(df)


def summarise(df):
    if "error" not in df:
        df["error"] = None
    ok = df[~df.failed]
    mean = ok.groupby(["engine", "workers", "fraction"], as_index=False)[["job_seconds", "startup_seconds", "peak_memory_gb"]].mean()
    failed = df[df.failed][["engine", "workers", "fraction", "error"]].drop_duplicates(["engine", "workers", "fraction"])
    save_json({"environment": environment(), "repeats": REPEATS, "mean": mean.to_dict(orient="records"),
               "failed": failed.to_dict(orient="records")}, "scalability.json")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    styles = {("pandas", 1): ("#8C8C8C", "pandas (1 core)"), ("spark", 1): ("#9DB9E0", "Spark local[1]"),
              ("spark", 2): ("#3A6FB5", "Spark local[2]"), ("spark", 4): ("#14213D", "Spark local[4]")}
    for (e, w), (c, lab) in styles.items():
        d = mean[(mean.engine == e) & (mean.workers == w)].sort_values("fraction")
        ax[0].plot(d.fraction * 100, d.job_seconds, marker="o", color=c, label=lab)
        ax[1].plot(d.fraction * 100, d.peak_memory_gb, marker="o", color=c, label=lab)
    ax[0].set_xlabel("Click-log size (% of 10.66 M rows)"); ax[0].set_ylabel("Processing time (s)")
    ax[1].set_xlabel("Click-log size (% of 10.66 M rows)"); ax[1].set_ylabel("Peak memory used (GB)")
    ax[0].set_title("Time to clean and aggregate the click log"); ax[1].set_title("Peak memory")
    ax[0].legend(frameon=False, fontsize=8)
    for a in ax:
        a.set_xticks([25, 50, 100, 200])
    fig.savefig(RESULTS / "fig_scalability.png", bbox_inches="tight", dpi=150); plt.close(fig)
    log.info("scalability done")


if __name__ == "__main__":
    import sys
    if "--summarise" in sys.argv:          # rebuild the summary and figure from scalability.csv only
        summarise(pd.read_csv(RESULTS / "scalability.csv"))
    else:
        main()
