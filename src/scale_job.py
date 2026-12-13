"""One timed run of the heavy step (clean + aggregate the click log into per-student features).

Run in a fresh process for each measurement so every Spark run starts a new JVM:
    python src/scale_job.py --engine spark --workers 2 --fraction 1.0
    python src/scale_job.py --engine pandas --fraction 0.5
Prints one JSON line with the timing and memory.
"""
import argparse
import json
import shutil
import time

from config import BRONZE, CUTOFF_DAY, ROOT, TOP_ACTIVITIES
from utils import PeakMemory

KEY = ["code_module", "code_presentation", "id_student"]
OFFSET = 10_000_000  # used to make a second, disjoint copy of the students for the 200% size


def run_pandas(frac, out):
    import pandas as pd
    sv = pd.read_parquet(BRONZE / "studentVle")
    if frac < 1:
        sv = sv[(sv.id_student % 4) < int(frac * 4)]
    if frac > 1:
        sv2 = sv.copy(); sv2["id_student"] += OFFSET
        sv = pd.concat([sv, sv2], ignore_index=True)
    vle = pd.read_parquet(BRONZE / "vle")[["id_site", "activity_type"]].drop_duplicates("id_site")
    sv = sv[sv.sum_click > 0].groupby(KEY + ["id_site", "date"], as_index=False)["sum_click"].sum()
    d = sv[sv.date <= CUTOFF_DAY].merge(vle, on="id_site", how="left")
    half = CUTOFF_DAY / 2
    d["c_before"] = d.sum_click.where(d.date < 0, 0)
    d["c_first"] = d.sum_click.where((d.date >= 0) & (d.date <= half), 0)
    d["c_second"] = d.sum_click.where(d.date > half, 0)
    d["c_last14"] = d.sum_click.where(d.date > CUTOFF_DAY - 14, 0)
    for a in TOP_ACTIVITIES:
        d[f"c_{a}"] = d.sum_click.where(d.activity_type == a, 0)
    agg = d.groupby(KEY).agg(clicks_total=("sum_click", "sum"), active_days=("date", "nunique"),
                             distinct_materials=("id_site", "nunique"), last_day=("date", "max"),
                             **{c: (c, "sum") for c in ["c_before", "c_first", "c_second", "c_last14"] + [f"c_{a}" for a in TOP_ACTIVITIES]})
    agg.reset_index().to_parquet(out)
    return len(sv), len(agg)


def run_spark(frac, out, workers):
    from pyspark.sql import functions as F
    from spark_etl import spark_session
    t0 = time.perf_counter()
    spark = spark_session(workers, app=f"scale-{workers}")
    spark.sparkContext.setLogLevel("ERROR")
    startup = time.perf_counter() - t0
    sv = spark.read.parquet(str(BRONZE / "studentVle"))
    if frac < 1:
        sv = sv.filter((F.col("id_student") % 4) < int(frac * 4))
    if frac > 1:
        sv = sv.unionByName(sv.withColumn("id_student", F.col("id_student") + OFFSET))
    vle = spark.read.parquet(str(BRONZE / "vle")).select("id_site", "activity_type").dropDuplicates(["id_site"])
    sv = sv.filter(F.col("sum_click") > 0).groupBy(*KEY, "id_site", "date").agg(F.sum("sum_click").alias("sum_click"))
    d = sv.filter(F.col("date") <= CUTOFF_DAY).join(F.broadcast(vle), "id_site", "left")
    half = CUTOFF_DAY / 2
    agg = d.groupBy(*KEY).agg(
        F.sum("sum_click").alias("clicks_total"), F.countDistinct("date").alias("active_days"),
        F.countDistinct("id_site").alias("distinct_materials"), F.max("date").alias("last_day"),
        F.sum(F.when(F.col("date") < 0, F.col("sum_click")).otherwise(0)).alias("c_before"),
        F.sum(F.when((F.col("date") >= 0) & (F.col("date") <= half), F.col("sum_click")).otherwise(0)).alias("c_first"),
        F.sum(F.when(F.col("date") > half, F.col("sum_click")).otherwise(0)).alias("c_second"),
        F.sum(F.when(F.col("date") > CUTOFF_DAY - 14, F.col("sum_click")).otherwise(0)).alias("c_last14"),
        *[F.sum(F.when(F.col("activity_type") == a, F.col("sum_click")).otherwise(0)).alias(f"c_{a}") for a in TOP_ACTIVITIES])
    agg.write.mode("overwrite").parquet(str(out))
    n = spark.read.parquet(str(out)).count()
    spark.stop()
    return startup, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["pandas", "spark"], required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--fraction", type=float, default=1.0)
    a = ap.parse_args()
    out = ROOT / "data" / "tmp" / f"scale_{a.engine}_{a.workers}_{a.fraction}"
    out.parent.mkdir(exist_ok=True)
    res = {"engine": a.engine, "workers": a.workers if a.engine == "spark" else 1, "fraction": a.fraction}
    with PeakMemory() as t:
        if a.engine == "pandas":
            rows, n = run_pandas(a.fraction, str(out) + ".parquet")
            res["startup_seconds"] = 0.0
        else:
            res["startup_seconds"], n = run_spark(a.fraction, out, a.workers)
    res.update({"wall_seconds": t.seconds, "job_seconds": t.seconds - res["startup_seconds"],
                "peak_memory_gb": t.peak_gb, "output_rows": n})
    shutil.rmtree(out, ignore_errors=True)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
