"""PySpark pipeline: CSV -> bronze Parquet -> cleaned silver tables -> gold feature table.

Usage:
    python src/spark_etl.py                    # full pipeline at the default cutoff (day 60)
    python src/spark_etl.py --cutoff 30        # gold features for another cutoff day
    python src/spark_etl.py --stage features   # reuse bronze/silver, rebuild features only
"""
import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from config import (BRONZE, CUTOFF_DAY, GOLD, RAW, SILVER, SPARK_DRIVER_MEMORY, SPARK_WORKERS,
                    TOP_ACTIVITIES)
from utils import PeakMemory, environment, get_logger, save_json

log = get_logger("spark_etl")

SCHEMAS = {
    "studentInfo": "code_module STRING, code_presentation STRING, id_student INT, gender STRING, region STRING, "
                   "highest_education STRING, imd_band STRING, age_band STRING, num_of_prev_attempts INT, "
                   "studied_credits INT, disability STRING, final_result STRING",
    "studentRegistration": "code_module STRING, code_presentation STRING, id_student INT, date_registration INT, date_unregistration INT",
    "studentVle": "code_module STRING, code_presentation STRING, id_student INT, id_site INT, date INT, sum_click INT",
    "vle": "id_site INT, code_module STRING, code_presentation STRING, activity_type STRING, week_from INT, week_to INT",
    "assessments": "code_module STRING, code_presentation STRING, id_assessment INT, assessment_type STRING, date INT, weight DOUBLE",
    "studentAssessment": "id_assessment INT, id_student INT, date_submitted INT, is_banked INT, score DOUBLE",
    "courses": "code_module STRING, code_presentation STRING, module_presentation_length INT",
}
KEY = ["code_module", "code_presentation", "id_student"]
RELATIVE = ["clicks_total", "active_days", "distinct_materials", "clicks_last_14d", "mean_score", "submission_rate",
            "weighted_score_points", "clicks_quiz", "clicks_oucontent", "clicks_forumng"]


def spark_session(workers=SPARK_WORKERS, app="oulad-dropout"):
    return (SparkSession.builder.master(f"local[{workers}]").appName(app)
            .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
            .config("spark.sql.shuffle.partitions", max(4, workers * 4))
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.enabled", "false")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


# ------------------------------------------------------------------ bronze
def ingest_bronze(spark):
    """Read every CSV with an explicit schema ('?' = missing) and store it as Parquet."""
    report = {}
    for name, schema in SCHEMAS.items():
        df = spark.read.csv(str(RAW / f"{name}.csv"), header=True, schema=schema, nullValue="?")
        df.write.mode("overwrite").parquet(str(BRONZE / name))
        df = spark.read.parquet(str(BRONZE / name))
        n = df.count()
        nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first().asDict()
        dups = n - df.dropDuplicates().count()
        report[name] = {"rows": n, "columns": len(df.columns), "exact_duplicates": dups,
                        "nulls": {k: int(v) for k, v in nulls.items() if v}}
        log.info("bronze %-20s rows=%d dups=%d nulls=%s", name, n, dups, report[name]["nulls"])
    return report


# ------------------------------------------------------------------ silver
def build_silver(spark):
    b = {n: spark.read.parquet(str(BRONZE / n)) for n in SCHEMAS}
    steps = {}

    info = b["studentInfo"].dropDuplicates()
    info = (info.withColumn("imd_band", F.when(F.col("imd_band") == "10-20", "10-20%").otherwise(F.col("imd_band")))
                .fillna({"imd_band": "Unknown"}))
    info.write.mode("overwrite").parquet(str(SILVER / "studentInfo"))
    steps["studentInfo"] = info.count()

    reg = b["studentRegistration"].dropDuplicates(KEY)
    reg.write.mode("overwrite").parquet(str(SILVER / "studentRegistration"))
    steps["studentRegistration"] = reg.count()

    vle = b["vle"].select("id_site", "activity_type").dropDuplicates(["id_site"])
    vle.write.mode("overwrite").parquet(str(SILVER / "vle"))

    sv = b["studentVle"]
    before = sv.count()
    # identical click rows logged twice are summed into one row per student/site/day
    sv = (sv.filter(F.col("sum_click") > 0)
            .groupBy(*KEY, "id_site", "date").agg(F.sum("sum_click").alias("sum_click")))
    sv.write.mode("overwrite").partitionBy("code_module").parquet(str(SILVER / "studentVle"))
    after = spark.read.parquet(str(SILVER / "studentVle")).count()
    steps["studentVle"] = {"before": before, "after": after}

    sa = b["studentAssessment"].dropDuplicates(["id_assessment", "id_student"])
    sa.write.mode("overwrite").parquet(str(SILVER / "studentAssessment"))
    steps["studentAssessment"] = sa.count()
    b["assessments"].write.mode("overwrite").parquet(str(SILVER / "assessments"))
    b["courses"].write.mode("overwrite").parquet(str(SILVER / "courses"))
    log.info("silver done: %s", steps)
    return steps


# ------------------------------------------------------------------ gold
def build_features(spark, cutoff):
    s = {n: spark.read.parquet(str(SILVER / n)) for n in
         ("studentInfo", "studentRegistration", "vle", "studentVle", "studentAssessment", "assessments", "courses")}

    # population: students still registered on the cutoff day (earlier leavers are already known)
    pop = (s["studentInfo"].join(s["studentRegistration"], KEY, "left")
           .filter(F.col("date_unregistration").isNull() | (F.col("date_unregistration") > cutoff))
           .join(s["courses"], ["code_module", "code_presentation"], "left")
           # main target: at risk of not completing = will withdraw or fail; secondary: withdraw only
           .withColumn("label", F.col("final_result").isin("Withdrawn", "Fail").cast("int"))
           .withColumn("label_withdrawn", (F.col("final_result") == "Withdrawn").cast("int")))

    # ---- VLE behaviour up to the cutoff
    clicks = (s["studentVle"].filter(F.col("date") <= cutoff)
              .join(F.broadcast(s["vle"]), "id_site", "left"))
    half = cutoff / 2.0
    agg = clicks.groupBy(*KEY).agg(
        F.sum("sum_click").alias("clicks_total"),
        F.countDistinct("date").alias("active_days"),
        F.countDistinct("id_site").alias("distinct_materials"),
        F.sum(F.when(F.col("date") < 0, F.col("sum_click")).otherwise(0)).alias("clicks_before_start"),
        F.sum(F.when((F.col("date") >= 0) & (F.col("date") <= half), F.col("sum_click")).otherwise(0)).alias("clicks_first_half"),
        F.sum(F.when(F.col("date") > half, F.col("sum_click")).otherwise(0)).alias("clicks_second_half"),
        F.sum(F.when(F.col("date") > cutoff - 14, F.col("sum_click")).otherwise(0)).alias("clicks_last_14d"),
        F.max("date").alias("last_active_day"),
        *[F.sum(F.when(F.col("activity_type") == a, F.col("sum_click")).otherwise(0)).alias(f"clicks_{a}")
          for a in TOP_ACTIVITIES],
    )
    agg = (agg.withColumn("days_since_last_activity", F.lit(cutoff) - F.col("last_active_day"))
              .withColumn("click_trend", (F.col("clicks_second_half") + 1) / (F.col("clicks_first_half") + 1))
              .drop("last_active_day"))

    # ---- assessments due by the cutoff
    due = s["assessments"].filter(F.col("date").isNotNull() & (F.col("date") <= cutoff))
    sub = s["studentAssessment"].filter(F.col("date_submitted") <= cutoff)
    n_due = due.groupBy("code_module", "code_presentation").agg(F.count("*").alias("assessments_due"))
    per_student = (sub.join(due, "id_assessment", "inner")
                   .groupBy("code_module", "code_presentation", "id_student").agg(
                       F.count("*").alias("assessments_submitted"),
                       F.avg("score").alias("mean_score"),
                       F.sum((F.col("date_submitted") > F.col("date")).cast("int")).alias("late_submissions"),
                       F.avg(F.col("date") - F.col("date_submitted")).alias("mean_days_early"),
                       F.sum(F.col("weight") * F.col("score") / 100.0).alias("weighted_score_points")))

    gold = (pop.join(agg, KEY, "left").join(n_due, ["code_module", "code_presentation"], "left")
               .join(per_student, KEY, "left"))
    zero_fill = [c for c in agg.columns if c not in KEY] + ["assessments_due", "assessments_submitted", "late_submissions", "weighted_score_points"]
    gold = (gold.fillna(0, subset=[c for c in zero_fill if c != "days_since_last_activity"])
                .fillna({"days_since_last_activity": cutoff + 1})
                .withColumn("submission_rate", F.when(F.col("assessments_due") > 0,
                            F.col("assessments_submitted") / F.col("assessments_due")).otherwise(F.lit(None).cast(T.DoubleType())))
                .withColumn("registered_days_before_start", -F.col("date_registration"))
                .drop("date_unregistration", "date_registration", "module_presentation_length"))
    # engagement relative to classmates in the same course run (percentile rank 0..1)
    course = ["code_module", "code_presentation"]
    for c in RELATIVE:
        w = Window.partitionBy(*course).orderBy(F.col(c).asc_nulls_first())
        gold = gold.withColumn(f"{c}_pct", F.percent_rank().over(w))
    out = GOLD / f"features_day{cutoff}"
    gold.repartition(4).write.mode("overwrite").parquet(str(out))
    n = spark.read.parquet(str(out)).count()
    log.info("gold day %d: %d student-course rows -> %s", cutoff, n, out)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "features"])
    ap.add_argument("--cutoff", type=int, default=CUTOFF_DAY)
    ap.add_argument("--workers", type=int, default=SPARK_WORKERS)
    args = ap.parse_args()
    spark = spark_session(args.workers)
    spark.sparkContext.setLogLevel("ERROR")
    timing = {"workers": args.workers, "cutoff": args.cutoff, "environment": environment()}
    with PeakMemory() as total:
        if args.stage == "all":
            with PeakMemory() as t:
                timing["bronze_report"] = ingest_bronze(spark)
            timing["bronze_seconds"] = t.seconds
            with PeakMemory() as t:
                timing["silver_rows"] = build_silver(spark)
            timing["silver_seconds"] = t.seconds
        with PeakMemory() as t:
            timing["gold_rows"] = build_features(spark, args.cutoff)
        timing["gold_seconds"] = t.seconds
    timing["total_seconds"], timing["peak_memory_gb"] = total.seconds, total.peak_gb
    save_json(timing, f"etl_day{args.cutoff}.json")
    log.info("ETL finished in %.1fs (peak %.2f GB)", total.seconds, total.peak_gb)
    spark.stop()


if __name__ == "__main__":
    main()
