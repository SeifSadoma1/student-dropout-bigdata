"""Interactive dashboard for the Explainable & Fair Student Dropout Prediction project.

Run locally:   streamlit run app/streamlit_app.py
It reads only the small result files in results/, so it also runs on Streamlit Community Cloud.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

RES = Path(__file__).resolve().parent.parent / "results"
BLUE, ORANGE, GREY, NAVY = "#3A6FB5", "#C8622A", "#8C8C8C", "#14213D"
OUTCOME_COLORS = {"Distinction": "#1B9E77", "Pass": BLUE, "Fail": GREY, "Withdrawn": ORANGE}

st.set_page_config(page_title="Student Dropout Early Warning", page_icon="🎓", layout="wide")


@st.cache_data
def load():
    j = lambda n: json.load(open(RES / n)) if (RES / n).exists() else None
    d = {"m60": j("metrics_day60.json"), "eda": j("eda_stats.json"), "etl": j("etl_day60.json"),
         "scal": j("scalability.json"),
         "sweep": {c: j(f"metrics_day{c}.json") for c in (30, 60, 90, 120)},
         "pred": pd.read_parquet(RES / "test_predictions.parquet"),
         "shap": pd.read_csv(RES / "shap_importance.csv", index_col=0)["mean_abs_shap"]}
    for n in ("eda_weekly_clicks.csv", "eda_by_module.csv"):
        d[n] = pd.read_csv(RES / n) if (RES / n).exists() else None
    return d


D = load()
M = D["m60"]
runs = M["runs"]

st.title("🎓 Explainable & Fair Student Dropout Prediction")
st.caption("Open University Learning Analytics Dataset (OULAD) · PySpark pipeline · XGBoost · SHAP · Fairlearn · "
           f"risk predicted on day {M['cutoff']} of each course; tested on the 2014J courses")

tabs = st.tabs(["Overview", "Model performance", "Explainability (SHAP)", "Fairness", "At-risk students", "Big data pipeline"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    eda = D["eda"]
    bronze = D["etl"]["bronze_report"]
    c = st.columns(4)
    c[0].metric("Course registrations", f"{bronze['studentInfo']['rows']:,}")
    c[1].metric("Click-log records", f"{bronze['studentVle']['rows']:,}")
    c[2].metric("Students still enrolled on day 60", f"{eda['gold_rows']:,}")
    c[3].metric("At risk (withdraw or fail)", f"{D['pred'].label.mean():.0%}", help="share in the 2014J test courses")
    left, right = st.columns(2)
    out = pd.Series(eda["final_result_counts"]).reindex(["Distinction", "Pass", "Fail", "Withdrawn"])
    fig = px.bar(x=out.index, y=out.values, color=out.index, color_discrete_map=OUTCOME_COLORS,
                 labels={"x": "Final result", "y": "Registrations"}, title="Final result of all registrations")
    fig.update_layout(showlegend=False, height=380)
    left.plotly_chart(fig, width="stretch")
    if D["eda_weekly_clicks.csv"] is not None:
        w = D["eda_weekly_clicks.csv"].sort_values(["final_result", "week"])
        fig = px.line(w, x="week", y="clicks_per_student", color="final_result", color_discrete_map=OUTCOME_COLORS,
                      labels={"week": "Course week", "clicks_per_student": "Clicks per student", "final_result": "Final result"},
                      title="Weekly online activity by final result")
        fig.add_vline(x=M["cutoff"] / 7, line_dash="dash", line_color=GREY, annotation_text="prediction day")
        fig.update_layout(height=380)
        right.plotly_chart(fig, width="stretch")
    st.info("Students who end up withdrawing or failing are already far less active in the first weeks. "
            "That early gap is what the model uses to raise a warning while there is still time to help.")

# ------------------------------------------------------------------ model
with tabs[1]:
    rows = []
    for k, lab in (("baseline", "Baseline: logistic regression, registration data only"),
                   ("proposed", "Proposed: XGBoost + PySpark behaviour features"),
                   ("ablation_lr_all", "Ablation: logistic regression + behaviour features"),
                   ("ablation_xgb_base", "Ablation: XGBoost, registration data only")):
        r = runs[k]
        rows.append({"Model": lab, "Accuracy": r["accuracy"], "Precision": r["precision"], "Recall": r["recall"],
                     "F1": r["f1"], "ROC-AUC": r["roc_auc"], "Threshold": r["threshold"]})
    tbl = pd.DataFrame(rows)
    st.subheader("Test set: 2014J courses (never used for training or tuning)")
    st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns if c != "Model"}), width="stretch", hide_index=True)
    left, right = st.columns(2)
    long = tbl.iloc[:2].melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    fig = px.bar(long, x="variable", y="value", color="Model", barmode="group", text_auto=".2f",
                 color_discrete_sequence=[BLUE, ORANGE], labels={"variable": "", "value": ""}, title="Baseline vs. proposed")
    fig.update_layout(height=400, legend=dict(orientation="h", y=-0.2))
    left.plotly_chart(fig, width="stretch")
    sw = [(c, D["sweep"][c]["runs"]) for c in (30, 60, 90, 120) if D["sweep"][c]]
    sdf = pd.DataFrame([{"Day": c, "Model": n, "ROC-AUC": r[k]["roc_auc"], "F1": r[k]["f1"]}
                        for c, r in sw for k, n in (("baseline", "Baseline"), ("proposed", "Proposed"))])
    fig = px.line(sdf, x="Day", y="ROC-AUC", color="Model", markers=True, color_discrete_sequence=[BLUE, ORANGE],
                  title="How early can we warn? (ROC-AUC by prediction day)")
    fig.update_layout(height=400, xaxis=dict(tickvals=[30, 60, 90, 120]))
    right.plotly_chart(fig, width="stretch")
    st.markdown("**Confusion matrices (test set)**")
    cc = st.columns(2)
    for col, k in zip(cc, ("baseline", "proposed")):
        m = runs[k]["confusion"]
        z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted: completes", "Predicted: at risk"], y=["Actual: completes", "Actual: at risk"],
                                   text=[[f"{v:,}" for v in r] for r in z], texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_layout(title=k.capitalize(), height=320, yaxis=dict(autorange="reversed"))
        col.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ SHAP
with tabs[2]:
    left, right = st.columns([1, 1])
    top = D["shap"].head(15)[::-1]
    fig = px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "Mean |SHAP value|", "y": ""},
                 title="Which features drive the risk score (test set)", color_discrete_sequence=[BLUE])
    fig.update_layout(height=520)
    left.plotly_chart(fig, width="stretch")
    if (RES / "fig_shap_summary.png").exists():
        right.image(str(RES / "fig_shap_summary.png"), caption="SHAP summary: red = high feature value, blue = low; "
                    "points to the right raise the predicted risk")
    st.subheader("Explain one student")
    P = D["pred"].sort_values("risk", ascending=False)
    sid = st.selectbox("Student (highest risk first)", P["id_student"].astype(str) + " · " + P["code_module"], index=0)
    row = P.iloc[list((P["id_student"].astype(str) + " · " + P["code_module"])).index(sid)]
    c = st.columns(5)
    c[0].metric("Predicted risk", f"{row.risk:.1%}")
    c[1].metric("Clicks by day 60", f"{int(row.clicks_total):,}")
    c[2].metric("Active days", int(row.active_days))
    c[3].metric("Assessments submitted", "–" if pd.isna(row.submission_rate) else f"{row.submission_rate:.0%}")
    c[4].metric("Actual result", row.final_result)
    st.write("**Main reasons for the risk score:** " + (row.top_reasons or "no feature raised the risk"))

# ------------------------------------------------------------------ fairness
with tabs[3]:
    fair = M["fairness"]
    attr = st.selectbox("Student group", ["imd_band", "age_band", "gender", "disability"],
                        format_func=lambda a: {"imd_band": "Deprivation (IMD band)", "age_band": "Age band", "gender": "Gender", "disability": "Disability"}[a])
    g = pd.DataFrame(fair["groups"][attr])
    long = g.melt(id_vars=[attr, "n"], value_vars=["accuracy", "recall", "fpr"])
    long["variable"] = long["variable"].map({"accuracy": "Accuracy", "recall": "Recall (at-risk students caught)", "fpr": "False alarm rate"})
    fig = px.bar(long, x=attr, y="value", color="variable", barmode="group", text_auto=".2f",
                 color_discrete_sequence=[BLUE, ORANGE, GREY], labels={attr: "", "value": "", "variable": ""},
                 title="Model quality by group (proposed model, test set)")
    fig.update_layout(height=420, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    s = fair["summary"][attr]
    st.caption(f"Equalized-odds difference on the test set: {s['test_equalized_odds_diff']:.3f} (0 = equal error rates for every group).")
    mit = fair["mitigation"]
    st.subheader(f"Mitigation: {mit['method']}")
    b, a = mit["before"], mit["after"]
    c = st.columns(4)
    c[0].metric("Equalized-odds gap", f"{a['equalized_odds_diff']:.3f}", f"{a['equalized_odds_diff'] - b['equalized_odds_diff']:+.3f}", delta_color="inverse")
    c[1].metric("F1", f"{a['f1']:.3f}", f"{a['f1'] - b['f1']:+.3f}")
    c[2].metric("Recall", f"{a['recall']:.3f}", f"{a['recall'] - b['recall']:+.3f}")
    c[3].metric("Accuracy", f"{a['accuracy']:.3f}", f"{a['accuracy'] - b['accuracy']:+.3f}")
    gb, ga = pd.DataFrame(b["by_group"]), pd.DataFrame(a["by_group"])
    k = mit["attribute"]
    cmp = pd.concat([gb.assign(stage="Before"), ga.assign(stage="After")])
    fig = px.bar(cmp, x=k, y="fpr", color="stage", barmode="group", color_discrete_sequence=[GREY, ORANGE],
                 labels={k: "", "fpr": "False alarm rate", "stage": ""}, title=f"False alarms by {k} before and after mitigation")
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ at-risk table
with tabs[4]:
    P = D["pred"].copy()
    for c in ("mean_score", "submission_rate", "days_since_last_activity"):
        P[c] = pd.to_numeric(P[c], errors="coerce")
    c = st.columns(3)
    mods = c[0].multiselect("Course module", sorted(P.code_module.unique()), default=sorted(P.code_module.unique()))
    thr = c[1].slider("Show students with risk at least", 0.0, 1.0, float(round(runs["proposed"]["threshold"], 2)), 0.01)
    fair_mode = c[2].toggle("Use fairness-adjusted decision", value=False)
    flag = "predicted_dropout_fair" if fair_mode else "predicted_dropout"
    view = P[P.code_module.isin(mods) & (P.risk >= thr)]
    if fair_mode:
        view = view[view[flag] == 1]
    view = view.sort_values("risk", ascending=False)
    st.write(f"**{len(view):,} students** flagged out of {len(P[P.code_module.isin(mods)]):,} in the selected courses.")
    show = view[["id_student", "code_module", "risk", "clicks_total", "active_days", "days_since_last_activity",
                 "submission_rate", "mean_score", "top_reasons", "final_result"]].rename(columns={
                 "id_student": "Student", "code_module": "Module", "risk": "Risk", "clicks_total": "Clicks (day 0-60)",
                 "active_days": "Active days", "days_since_last_activity": "Days inactive", "submission_rate": "Submitted",
                 "mean_score": "Mean score", "top_reasons": "Main reasons", "final_result": "Actual result"})
    st.dataframe(show.style.format({"Risk": "{:.1%}", "Submitted": "{:.0%}", "Mean score": "{:.0f}", "Days inactive": "{:.0f}"}, na_rep="–")
                 .background_gradient(subset=["Risk"], cmap="Oranges"), width="stretch", hide_index=True, height=480)
    st.download_button("Download this list (CSV)", show.to_csv(index=False), "at_risk_students.csv", "text/csv")

# ------------------------------------------------------------------ pipeline
with tabs[5]:
    st.markdown("""
**Pipeline:** CSV files → PySpark ingestion with explicit schemas → **bronze** Parquet → cleaning and de-duplication →
**silver** Parquet (click log partitioned by course module) → feature engineering up to the prediction day → **gold** feature table →
scikit-learn / XGBoost → SHAP and Fairlearn → this dashboard.
""")
    rep = pd.DataFrame([{"Table": k, "Rows": v["rows"], "Exact duplicate rows": v["exact_duplicates"],
                         "Missing values": sum(v["nulls"].values())} for k, v in D["etl"]["bronze_report"].items()])
    st.dataframe(rep, width="stretch", hide_index=True)
    sr = D["etl"]["silver_rows"]["studentVle"]
    st.caption(f"Click log: {sr['before']:,} raw rows → {sr['after']:,} after removing zero clicks and merging duplicate "
               f"student/material/day rows. Full Spark ETL: {D['etl']['total_seconds']:.0f} s.")
    if D["scal"]:
        sm = pd.DataFrame(D["scal"]["mean"])
        sm["Engine"] = sm.apply(lambda r: "pandas (1 core)" if r.engine == "pandas" else f"Spark local[{int(r.workers)}]", axis=1)
        sm["Data size"] = (sm.fraction * 100).astype(int).astype(str) + "%"
        fig = px.line(sm, x="fraction", y="job_seconds", color="Engine", markers=True,
                      labels={"fraction": "Share of the click log (100% = 10.66 M rows)", "job_seconds": "Processing time (s)"},
                      title="Scalability: time to clean and aggregate the click log",
                      color_discrete_sequence=[GREY, "#9DB9E0", BLUE, NAVY])
        fig.update_layout(height=400, xaxis=dict(tickvals=[0.25, 0.5, 1.0, 2.0], tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
        if D["scal"].get("failed"):
            st.warning("Runs that did not finish: " + "; ".join(f"{f['engine']} at {int(f['fraction'] * 100)}%" for f in D["scal"]["failed"]))
