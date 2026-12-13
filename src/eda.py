"""Exploratory data analysis. Heavy aggregations run in Spark; small results are plotted with matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from config import CUTOFF_DAY, GOLD, RESULTS, SILVER
from spark_etl import spark_session
from utils import get_logger, save_json

log = get_logger("eda")
C = {"Withdrawn": "#C8622A", "Fail": "#8C8C8C", "Pass": "#3A6FB5", "Distinction": "#1B9E77"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def main():
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    info = spark.read.parquet(str(SILVER / "studentInfo"))
    sv = spark.read.parquet(str(SILVER / "studentVle"))
    stats = {}

    # outcome distribution (all registrations)
    out = info.groupBy("final_result").count().toPandas().set_index("final_result")["count"]
    stats["final_result_counts"] = out.to_dict()
    by_module = (info.groupBy("code_module").agg(F.count("*").alias("n"),
                 F.avg((F.col("final_result") == "Withdrawn").cast("int")).alias("withdrawn_rate"))
                 .orderBy("code_module").toPandas())
    stats["withdrawn_rate_by_module"] = by_module.set_index("code_module")["withdrawn_rate"].round(4).to_dict()

    # weekly clicks per student by final outcome: a Spark aggregation over all click rows
    weekly = (sv.join(info.select("code_module", "code_presentation", "id_student", "final_result"),
                      ["code_module", "code_presentation", "id_student"])
              .withColumn("week", F.floor(F.col("date") / 7))
              .groupBy("final_result", "week").agg(F.sum("sum_click").alias("clicks")))
    n_by_outcome = info.groupBy("final_result").count()
    weekly = (weekly.join(n_by_outcome, "final_result")
              .withColumn("clicks_per_student", F.col("clicks") / F.col("count")).toPandas())

    # dropout rate by sensitive group (registrations, all outcomes)
    groups = {}
    for g in ["gender", "age_band", "disability", "imd_band", "highest_education"]:
        d = (info.groupBy(g).agg(F.count("*").alias("n"),
             F.avg((F.col("final_result") == "Withdrawn").cast("int")).alias("rate")).orderBy(g).toPandas())
        groups[g] = d
        stats[f"withdrawn_rate_by_{g}"] = {str(k): round(v, 4) for k, v in zip(d[g], d["rate"])}

    # descriptive statistics of the gold features (Spark summary)
    gold = spark.read.parquet(str(GOLD / f"features_day{CUTOFF_DAY}"))
    num_cols = ["clicks_total", "active_days", "distinct_materials", "days_since_last_activity",
                "assessments_submitted", "mean_score", "submission_rate", "studied_credits"]
    desc = gold.select(num_cols).summary("count", "mean", "stddev", "min", "50%", "max").toPandas().set_index("summary")
    stats["gold_summary"] = desc.to_dict()
    by_label = gold.groupBy("label").agg(*[F.avg(c).alias(c) for c in num_cols]).toPandas().set_index("label")
    stats["gold_mean_by_label"] = by_label.round(3).to_dict()
    stats["gold_rows"], stats["gold_dropout_rate"] = gold.count(), gold.agg(F.avg("label")).first()[0]
    gp = gold.select(num_cols + ["label"]).toPandas()
    corr = gp.corr(numeric_only=True)["label"].drop("label").sort_values()
    stats["correlation_with_dropout"] = corr.round(3).to_dict()
    spark.stop()

    # ---------- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    order = ["Distinction", "Pass", "Fail", "Withdrawn"]
    vals = [out.get(k, 0) for k in order]
    b = ax[0].bar(order, vals, color=[C[k] for k in order])
    ax[0].bar_label(b, labels=[f"{v:,}\n({v / sum(vals):.0%})" for v in vals], fontsize=8)
    ax[0].set_title("Final result of 32,593 registrations"); ax[0].set_ylabel("Registrations")
    ax[0].set_ylim(0, max(vals) * 1.25)
    ax[1].bar(by_module["code_module"], by_module["withdrawn_rate"] * 100, color="#C8622A")
    ax[1].set_title("Withdrawal rate by course module"); ax[1].set_ylabel("Withdrawn (%)")
    fig.savefig(RESULTS / "fig_eda_outcomes.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k in order:
        d = weekly[(weekly.final_result == k) & (weekly.week.between(-4, 38))].sort_values("week")
        ax.plot(d.week, d.clicks_per_student, label=k, color=C[k], lw=2 if k == "Withdrawn" else 1.4)
    ax.axvline(CUTOFF_DAY / 7, color="#555", ls="--", lw=1)
    ax.text(CUTOFF_DAY / 7 + 0.3, ax.get_ylim()[1] * 0.92, f"prediction cutoff (day {CUTOFF_DAY})", fontsize=8)
    ax.set_xlabel("Course week"); ax.set_ylabel("Clicks per student")
    ax.set_title("Weekly VLE activity by final result (8.46 M click records)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(RESULTS / "fig_eda_weekly_clicks.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for a, g in zip(ax, ["gender", "age_band", "disability", "imd_band"]):
        d = groups[g]
        a.bar(d[g].astype(str), d["rate"] * 100, color="#3A6FB5")
        a.set_title(g); a.tick_params(axis="x", rotation=60, labelsize=7)
    ax[0].set_ylabel("Withdrawn (%)")
    fig.suptitle("Withdrawal rate by student group (all registrations)", fontsize=10, y=1.06)
    fig.savefig(RESULTS / "fig_eda_groups.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    colors = ["#C8622A" if v > 0 else "#3A6FB5" for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Correlation with dropout (point-biserial)")
    ax.set_title(f"Day-{CUTOFF_DAY} features vs. dropout ({len(gp):,} students)")
    fig.savefig(RESULTS / "fig_eda_correlation.png"); plt.close(fig)

    weekly[weekly.week.between(-4, 38)].sort_values(["final_result", "week"])[["final_result", "week", "clicks_per_student"]].to_csv(RESULTS / "eda_weekly_clicks.csv", index=False)
    by_module.to_csv(RESULTS / "eda_by_module.csv", index=False)
    save_json(stats, "eda_stats.json")
    log.info("EDA done: %s", {k: v for k, v in stats.items() if k in ("gold_rows", "gold_dropout_rate", "correlation_with_dropout")})


if __name__ == "__main__":
    main()
